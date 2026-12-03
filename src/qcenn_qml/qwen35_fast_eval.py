"""Paired, zero-shot FastEval-50 and differentiable QCeNN temperature distillation.

No datasets/dill dependency, no benchmark training, no measured quantum circuits.
Only per-head inverse temperature is learned; pretrained Qwen weights stay frozen.
Hard ternary scores in forward, straight-through gradient through quantization
during calibration. Native attention is not a candidate fallback.
"""
import argparse
import contextlib
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter

from .qwen35_attention import MODEL, allowed_mask, ternary, replacement, fresh_stats, save_report

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
TASKS = {
    "mmlu-pro": ("TIGER-Lab/MMLU-Pro", "data/test-", ".parquet", "test"),
    "piqa": ("lighteval/piqa", "plain_text/validation-", ".parquet", "validation"),
    "mmmlu-de": ("openai/MMMLU", "test/mmlu_DE-DE.csv", ".csv", "test DE_DE"),
    "gpqa": ("Idavidrein/gpqa", "gpqa_diamond.csv", ".csv", "diamond"),
}
WIKITEXT_REVISION = "f776294184f13b8ff2337b3841cf9269a6216d1e"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_files(repo, prefix, extension, revision=None):
    """Resolve immutable revision before fetching raw files. Never import datasets."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    info = api.dataset_info(repo, revision=revision)
    rev = info.sha
    if not rev:
        raise RuntimeError("Dataset revision was not resolved")
    names = sorted(s.rfilename for s in info.siblings
                   if s.rfilename.startswith(prefix) and s.rfilename.endswith(extension))
    if not names:
        raise RuntimeError(f"No {prefix} files in {repo}@{rev}")
    paths = [Path(hf_hub_download(repo, n, repo_type="dataset", revision=rev)) for n in names]
    return paths, {"repo": repo, "revision": rev,
                   "files": [{"name": n, "sha256": sha256(p)} for n,p in zip(names,paths)]}


def read_rows(paths):
    rows = []
    for path in paths:
        if path.suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows.extend(csv.DictReader(f))
        elif path.suffix == ".parquet":
            import pyarrow.parquet as pq
            rows.extend(pq.read_table(path).to_pylist())
        else:
            raise ValueError(f"Unsupported data format {path.suffix}")
    return rows


def convert(task, row, index, seed):
    if task == "mmlu-pro":
        question, choices = row["question"], list(row["options"])
        gold = int(row["answer_index"])
        subject = row.get("category", "")
    elif task == "piqa":
        question, choices = row["goal"], [row["sol1"], row["sol2"]]
        gold, subject = int(row["label"]), "physical commonsense"
    elif task == "mmmlu-de":
        question, choices = row["Question"], [row[x] for x in "ABCD"]
        gold, subject = LETTERS.index(row["Answer"].strip().upper()), row.get("Subject", "")
    elif task == "gpqa":
        question = row["Question"]
        choices = [row["Correct Answer"]]+[row[f"Incorrect Answer {i}"] for i in (1,2,3)]
        order = list(range(4))
        random.Random(f"{seed}:gpqa:{index}:options").shuffle(order)
        choices, gold = [choices[i] for i in order], order.index(0)
        subject = row.get("Subdomain", "")
    else:
        raise ValueError(task)
    if not isinstance(question,str) or not question.strip() or not 2 <= len(choices) <= 26 or not 0 <= gold < len(choices):
        raise ValueError(f"Invalid labelled question {task}/{index}")
    if any(not isinstance(c,str) or not c.strip() for c in choices):
        raise ValueError(f"Empty answer choice {task}/{index}")
    return {"id": index, "question":question,"choices":choices,"gold":gold,"subject":subject}


def sampled_questions(task, n, seed, local_gpqa=None, revision=None):
    repo, prefix, ext, split = TASKS[task]
    if task == "gpqa" and local_gpqa:
        paths = [Path(local_gpqa)]
        manifest = {"repo": repo, "revision": None, "local_authorized_file_sha256": sha256(paths[0])}
    else:
        paths, manifest = dataset_files(repo,prefix,ext,revision)
    rows = read_rows(paths)
    if n > len(rows):
        raise ValueError("Insufficient benchmark rows")
    ids = random.Random(f"{seed}:{task}").sample(range(len(rows)),n)
    questions = [convert(task,rows[i],i,seed) for i in ids]
    manifest.update(split=split, population=len(rows), sampled_ids=ids)
    return questions, manifest


def question_prompt(task, item):
    options = "\n".join(f"{LETTERS[i]}. {choice}" for i,choice in enumerate(item["choices"]))
    if task == "mmmlu-de":
        return f"Wähle die richtige Antwort. Antworte nur mit dem Buchstaben.\n\n{item['question']}\n{options}\nAntwort:"
    return f"Choose the correct answer. Answer with the letter only.\n\n{item['question']}\n{options}\nAnswer:"


def label_tokens(tokenizer, prompt, n):
    """Require a common tokenized prefix and a one-token answer continuation."""
    ids = tokenizer.encode(prompt,add_special_tokens=False)
    labels = []
    for letter in LETTERS[:n]:
        full = tokenizer.encode(prompt+" "+letter,add_special_tokens=False)
        if full[:-1] != ids or len(full) != len(ids)+1:
            raise ValueError("Answer labels are not single-token stable continuations")
        labels.append(full[-1])
    if len(set(labels)) != n:
        raise ValueError("Answer token collision")
    return ids,labels


def load_model(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForImageTextToText
    from huggingface_hub import HfApi
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    # Pin once for paired model comparisons and calibration checkpoint reuse.
    rev = args.revision or HfApi().model_info(args.model).sha
    if not rev:
        raise RuntimeError("No model revision resolved")
    dtype = torch.bfloat16 if args.device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model,revision=rev)
    model = AutoModelForImageTextToText.from_pretrained(args.model,revision=rev,
        attn_implementation="eager",dtype=dtype).to(args.device).eval()
    model.requires_grad_(False)
    cfg = model.config.text_config
    full = [i for i,t in enumerate(cfg.layer_types) if t=="full_attention"]
    if cfg.model_type != "qwen3_5_text" or not full:
        raise ValueError("Expected Qwen3.5")
    return tok,model,rev,full,cfg.num_attention_heads


@contextlib.contextmanager
def learned_kernel(layers, params, args, calls, ste=False):
    """Hard ternary forward with trainable per-head positive temperatures.

    The STE only supplies an approximate backward gradient through Q/K. At
    evaluation this is exactly the clipped ternary probability family, with
    a different temperature per layer/head. No changes to frozen projections.
    """
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as native
    original = native.eager_attention_forward
    target = set(layers)

    def kernel(module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
        idx = module.layer_idx
        if idx not in target:
            return original(module,query,key,value,attention_mask,scaling=scaling,dropout=dropout,**kwargs)
        if module.training or dropout:
            raise RuntimeError("Frozen inference-mode backbone required")
        calls[str(idx)] = calls.get(str(idx),0)+1
        k = native.repeat_kv(key,module.num_key_value_groups)
        v = native.repeat_kv(value,module.num_key_value_groups)
        allowed = allowed_mask(query,k,attention_mask)
        def quant(x):
            hard = ternary(x,args.threshold)
            if not ste:
                return hard
            soft = (x.float()/x.float().square().mean(-1,keepdim=True).add(1e-8).sqrt()).clamp(-1,1)
            return hard + (soft-soft.detach())
        q,k = quant(query),quant(k)
        temp = params[str(idx)].exp().view(1,-1,1,1)
        scores = torch.matmul(q,k.transpose(-2,-1))/(math.sqrt(q.shape[-1])*temp)
        weights = scores.clamp(max=args.cap).masked_fill(~allowed,-torch.inf).softmax(-1)
        return torch.matmul(weights.to(v.dtype),v).transpose(1,2).contiguous(), weights.to(query.dtype)

    native.eager_attention_forward=kernel
    try:
        yield
    finally:
        native.eager_attention_forward=original


def logits(model,ids):
    return model(input_ids=ids,use_cache=False).logits[0].float()


def check_calls(layers,calls):
    if any(calls.get(str(i),0)<1 for i in layers):
        raise RuntimeError("Requested replacement kernel did not execute")


def make_args(args):
    # Existing untrained kernel unchanged.
    from types import SimpleNamespace
    return SimpleNamespace(mode="exact",features=256,threshold=args.threshold,
                           temperature=1.,cap=args.cap)


@contextlib.contextmanager
def candidate(name,layers,params,args,hybrids=None):
    if hybrids and name in hybrids:
        from .qwen35_hybrid import hybrid_kernel
        model,bank=hybrids[name]
        calls={}
        with hybrid_kernel(model,bank,layers,calls):
            yield calls
        check_calls(layers,calls)
    elif name.startswith("trained"):
        calls={}
        with learned_kernel(layers,params,args,calls):
            yield calls
        check_calls(layers,calls)
    else:
        stats=fresh_stats()
        with replacement(layers,make_args(args),stats,fresh_stats()):
            yield stats["calls"]
        check_calls(layers,stats["calls"])


def load_calibration(args,revision,full,heads):
    import torch
    if not args.calibration:
        return None
    ck=json.loads(Path(args.calibration).read_text())
    if (ck["model"]!=args.model or ck["revision"]!=revision or ck["layers"]!=full
        or ck["heads"]!=heads or ck["threshold"]!=args.threshold or ck["cap"]!=args.cap):
        raise ValueError("Calibration checkpoint does not match model or quantization")
    params={str(i):torch.tensor(ck["log_temperatures"][str(i)],device=args.device,dtype=torch.float32)
            for i in full}
    if any(p.shape!=(heads,) or not torch.isfinite(p).all() for p in params.values()):
        raise ValueError("Invalid learned temperature")
    return params


def run_eval(args):
    import torch
    from .recurrent_mnist import provenance
    directory=Path(args.output_dir)
    directory.mkdir(parents=True,exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use a fresh output directory")
    tasks=args.tasks.split(",")
    if len(set(tasks))!=len(tasks) or any(t not in TASKS for t in tasks):
        raise ValueError("Unknown or duplicate benchmark")
    tok,model,rev,full,heads=load_model(args)
    params=load_calibration(args,rev,full,heads)
    pinned = json.loads(Path(args.benchmark_manifest).read_text())["datasets"] if args.benchmark_manifest else {}
    if not {3,7,11,15,19,23}<=set(full):
        raise ValueError("Expected Qwen3.5-0.8B attention layout")
    configs={"baseline":[], "qcenn-1":[11], "qcenn-4":[3,7,11,15],
             "qcenn-5":full[:-1],"qcenn-6":full}
    if params is not None:
        configs["trained-6"]=full
    hybrids={}
    if args.hybrid_initial or args.hybrid_checkpoint:
        from .qwen35_hybrid import load_bank
        if not (args.hybrid_initial and args.hybrid_checkpoint):
            raise ValueError("Provide both initial and trained hybrid checkpoints")
        init=load_bank(model,args.hybrid_initial,args.model,rev,args.device)
        trained=load_bank(model,args.hybrid_checkpoint,args.model,rev,args.device)
        if init.options()!=trained.options():
            raise ValueError("Initial and trained hybrid options differ")
        if args.hybrid_only:
            configs={"baseline":[], "qcenn-6":full}
        all_layers=sorted(trained.full+trained.delta)
        configs.update({"hybrid-initial-all":all_layers,"hybrid-trained-full":trained.full,
                        "hybrid-trained-delta":trained.delta,"hybrid-trained-all":all_layers})
        hybrids={"hybrid-initial-all":(model,init),**{n:(model,trained) for n in configs if n.startswith("hybrid-trained")}}
    generation_names=args.generation_configs.split(",") if args.generation_configs else list(configs)
    if not set(generation_names)<=set(configs):
        raise ValueError("Unknown generation configuration")
    report={"experiment":"qwen35_fast_eval_50","status":"RUNNING",
            "model":args.model,"revision":rev,"source":provenance(),"configuration":vars(args),
            "configs":configs,"benchmark_protocol":"zero-shot single-token answer-letter likelihood, no CoT",
            "classical_probability_emulation":True,"measured_quantum_circuits":0,
            "pretrained_weights_frozen":True,"datasets":{},"generation":{},
            "hybrid_options":trained.options() if hybrids else None,
            "hybrid_checkpoint_sha256":sha256(Path(args.hybrid_checkpoint)) if hybrids else None,
            "hybrid_initial_sha256":sha256(Path(args.hybrid_initial)) if hybrids else None}
    save_report(directory,report)
    try:
        with torch.inference_mode():
            for task in tasks:
                try:
                    previous = pinned.get(task, {}).get("manifest", {})
                    questions,manifest=sampled_questions(task,args.limit,args.seed,args.gpqa_csv,previous.get("revision"))
                    if previous and manifest != previous:
                        raise ValueError("Benchmark manifest differs from the paired baseline")
                except Exception as exc:
                    # Explicit missing dataset; never silently replace it with a different dataset.
                    report["datasets"][task]={"status":"UNAVAILABLE","error":str(exc)}
                    save_report(directory,report)
                    print(task,"UNAVAILABLE",str(exc),flush=True)
                    continue
                section={"status":"RUNNING","manifest":manifest,"rows":[]}
                report["datasets"][task]=section
                for item in questions:
                    prompt=question_prompt(task,item)
                    ids,labels=label_tokens(tok,prompt,len(item["choices"]))
                    if len(ids)>args.max_context:
                        raise ValueError(f"Question {task}/{item['id']} exceeds context budget; no truncation")
                    ids=torch.tensor([ids],device=args.device)
                    row={"id":item["id"],"subject":item["subject"],"gold":item["gold"],"predictions":{}}
                    for name,layers in configs.items():
                        start=perf_counter()
                        with candidate(name,layers,params,args,hybrids):
                            raw=logits(model,ids)[-1,labels]
                        p=raw.log_softmax(-1)
                        if not torch.isfinite(p).all():
                            raise RuntimeError("Nonfinite option scores")
                        row["predictions"][name]={"choice":int(p.argmax()),"correct":int(p.argmax())==item["gold"],
                             "option_nll":float(-p[item["gold"]]),"seconds":perf_counter()-start}
                    # No question text or answer text in exported results, especially GPQA.
                    section["rows"].append(row)
                    print(task,len(section["rows"]),"/",args.limit,
                          " ".join(f"{n}:{int(row['predictions'][n]['correct'])}" for n in configs),flush=True)
                    save_report(directory,report)
                base=[x["predictions"]["baseline"] for x in section["rows"]]
                section["summary"]={}
                for name in configs:
                    pred=[x["predictions"][name] for x in section["rows"]]
                    n=len(pred)
                    wins=sum(p["correct"] and not b["correct"] for b,p in zip(base,pred))
                    losses=sum(b["correct"] and not p["correct"] for b,p in zip(base,pred))
                    discord=wins+losses
                    pvalue=min(1.,2*sum(math.comb(discord,i) for i in range(min(wins,losses)+1))/2**discord) if discord else 1.
                    section["summary"][name]={"n":n,"correct":sum(p["correct"] for p in pred),
                        "accuracy":sum(p["correct"] for p in pred)/n,
                        "agreement_with_baseline":sum(p["choice"]==b["choice"] for b,p in zip(base,pred))/n,
                        "mean_option_nll":sum(p["option_nll"] for p in pred)/n,
                        "wins_vs_baseline":wins,"losses_vs_baseline":losses,"mcnemar_exact_p":pvalue,
                        "seconds":sum(p["seconds"] for p in pred)}
                section["status"]="COMPLETE"
                save_report(directory,report)
            if args.lm_test_windows:
                paths, manifest = dataset_files("Salesforce/wikitext","wikitext-2-raw-v1/test-",
                                                ".parquet",WIKITEXT_REVISION)
                text = "\n\n".join(r["text"] for r in read_rows(paths) if r["text"] and r["text"].strip())
                need = args.lm_test_windows * args.lm_seq_len
                tokens = tok.encode(text[:need*20],add_special_tokens=False)
                if len(tokens)<need:
                    raise ValueError("Insufficient held-out WikiText tokens")
                lm = {"manifest":manifest,"tokens_per_configuration":args.lm_test_windows*(args.lm_seq_len-1),
                      "windows":args.lm_test_windows,"seq_len":args.lm_seq_len,"summary":{}}
                totals = {name:{"nll":0.0,"kl":0.0,"matches":0} for name in configs}
                for j in range(args.lm_test_windows):
                    ids = torch.tensor([tokens[j*args.lm_seq_len:(j+1)*args.lm_seq_len]],device=args.device)
                    targets=ids[0,1:]
                    base=logits(model,ids)[:-1].log_softmax(-1)
                    for name,layers in configs.items():
                        if name=="baseline":
                            p=base
                        else:
                            with candidate(name,layers,params,args,hybrids):
                                p=logits(model,ids)[:-1].log_softmax(-1)
                        totals[name]["nll"]+=float(-p.gather(-1,targets[:,None]).sum())
                        totals[name]["kl"]+=float((base.exp()*(base-p)).sum())
                        totals[name]["matches"]+=int((base.argmax(-1)==p.argmax(-1)).sum())
                    print("LM_TEST",j+1,"/",args.lm_test_windows,flush=True)
                n=lm["tokens_per_configuration"]
                bn=totals["baseline"]["nll"]/n
                for name,t in totals.items():
                    nll=t["nll"]/n
                    lm["summary"][name]={"nll":nll,"perplexity":math.exp(nll),"delta_nll":nll-bn,
                        "mean_kl_teacher_to_candidate":t["kl"]/n,"top1_agreement":t["matches"]/n}
                report["language_model"]=lm
                save_report(directory,report)
            if args.generate:
                prompt=tok.apply_chat_template([{"role":"user","content":args.prompt}],
                    tokenize=False,add_generation_prompt=True,enable_thinking=False)
                prefix=tok.encode(prompt,add_special_tokens=False)
                stop_ids=set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id,list)
                             else [model.generation_config.eos_token_id])
                stop_ids.add(tok.eos_token_id)
                for name in generation_names:
                    layers=configs[name]
                    ids=torch.tensor([prefix],device=args.device)
                    out=[]
                    with candidate(name,layers,params,args,hybrids):
                        for _ in range(args.generate):
                            token=int(logits(model,ids)[-1].argmax())
                            if token in stop_ids:
                                break
                            out.append(token)
                            ids=torch.cat((ids,torch.tensor([[token]],device=args.device)),dim=-1)
                    report["generation"][name]={"prompt":args.prompt,"response":tok.decode(out,skip_special_tokens=True)}
                    print("PROMPT",name,report["generation"][name]["response"],flush=True)
            report["status"]="COMPLETE" if all(x["status"]=="COMPLETE" for x in report["datasets"].values()) else "PARTIAL"
    except BaseException as exc:
        report["status"]="FAILED"
        report["error"]=str(exc)
        raise
    finally:
        save_report(directory,report)
    return report


def calibration_windows(tok,args):
    """Fixed train/validation split, no downstream benchmark questions."""
    windows={}
    manifest={}
    for split,count in [("train",args.train_windows),("validation",args.val_windows)]:
        paths,meta=dataset_files("Salesforce/wikitext",f"wikitext-2-raw-v1/{split}-",
                                 ".parquet",WIKITEXT_REVISION)
        text="\n\n".join(r["text"] for r in read_rows(paths) if r["text"] and r["text"].strip())
        # Fixed, disjoint official splits, tokenize only necessary prefix.
        tokens=tok.encode(text[:count*args.seq_len*20],add_special_tokens=False)
        if len(tokens)<count*args.seq_len:
            raise ValueError("Insufficient calibration text")
        windows[split]=[tokens[i*args.seq_len:(i+1)*args.seq_len] for i in range(count)]
        manifest[split]=meta
    return windows,manifest


def run_train(args):
    import torch
    from .recurrent_mnist import provenance
    directory=Path(args.output_dir)
    directory.mkdir(parents=True,exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use a fresh output directory")
    tok,model,rev,full,heads=load_model(args)
    windows,manifest=calibration_windows(tok,args)
    params=torch.nn.ParameterDict({str(i):torch.nn.Parameter(torch.zeros(heads,device=args.device))
                                   for i in full})
    opt=torch.optim.Adam(params.parameters(),lr=args.lr)
    report={"experiment":"qwen35_temperature_distillation","status":"RUNNING","model":args.model,
            "revision":rev,"layers":full,"heads":heads,"trainable_parameters":len(full)*heads,
            "source":provenance(),"configuration":vars(args),"datasets":manifest,
            "history":[],"pretrained_weights_frozen":True,"classical_probability_emulation":True,
            "training":"Adam on per-head log temperatures; straight-through ternary gradients; no weight updates"}
    save_report(directory,report)
    def loss(window,training):
        ids=torch.tensor([window],device=args.device)
        with torch.no_grad():
            teacher=logits(model,ids)[:-1].log_softmax(-1)
        calls={}
        with learned_kernel(full,params,args,calls,ste=training):
            student=logits(model,ids)[:-1].log_softmax(-1)
        check_calls(full,calls)
        kl=(teacher.exp()*(teacher-student)).sum(-1).mean()
        targets=ids[0,1:]
        nll=-student.gather(-1,targets[:,None]).mean()
        base_nll=-teacher.gather(-1,targets[:,None]).mean()
        agreement=(teacher.argmax(-1)==student.argmax(-1)).float().mean()
        return kl+args.nll_weight*nll,kl,nll-base_nll,agreement

    @torch.no_grad()
    def validate(step):
        vals=[loss(w,False)[1:] for w in windows["validation"]]
        m=[sum(float(v[j]) for v in vals)/len(vals) for j in range(3)]
        row={"step":step,"validation_kl":m[0],"validation_delta_nll":m[1],"validation_agreement":m[2]}
        if not all(math.isfinite(x) for x in m):
            raise RuntimeError("Nonfinite validation")
        report["history"].append(row)
        print("VALIDATION",json.dumps(row),flush=True)
        return row

    def checkpoint(row):
        ck={"model":args.model,"revision":rev,"layers":full,"heads":heads,
            "threshold":args.threshold,"cap":args.cap,"validation":row,
            "log_temperatures":{k:p.detach().cpu().tolist() for k,p in params.items()}}
        (directory/"calibration.json").write_text(json.dumps(ck,indent=2)+"\n")
    try:
        best=validate(0)
        checkpoint(best)
        rng=random.Random(args.seed)
        order=list(range(args.train_windows))
        for step in range(1,args.steps+1):
            if (step-1)%len(order)==0:
                rng.shuffle(order)
            window=windows["train"][order[(step-1)%len(order)]]
            opt.zero_grad(set_to_none=True)
            objective,kl,dnll,agree=loss(window,True)
            if not torch.isfinite(objective):
                raise RuntimeError("Nonfinite calibration objective")
            objective.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params.values()):
                raise RuntimeError("Missing or nonfinite calibration gradient")
            torch.nn.utils.clip_grad_norm_(params.parameters(),1.)
            opt.step()
            with torch.no_grad():
                for p in params.values():
                    p.clamp_(math.log(.1),math.log(10.))
            print("TRAIN",step,"KL",float(kl.detach()),"delta_nll",float(dnll.detach()),flush=True)
            if step%args.eval_every==0 or step==args.steps:
                row=validate(step)
                if row["validation_kl"]<best["validation_kl"]:
                    best=row
                    checkpoint(best)
                report["best_validation"]=best
                save_report(directory,report)
        report["status"]="COMPLETE"
    except BaseException as exc:
        report["status"]="FAILED"; report["error"]=str(exc)
        raise
    finally:
        save_report(directory,report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="command",required=True)
    for command in ("eval","train"):
        p=subs.add_parser(command)
        p.add_argument("--model",default=MODEL)
        p.add_argument("--revision")
        p.add_argument("--device",default="cuda")
        p.add_argument("--threads",type=int,default=16)
        p.add_argument("--seed",type=int,default=42)
        p.add_argument("--threshold",type=float,default=.5)
        p.add_argument("--cap",type=float,default=4.)
        p.add_argument("--output-dir",required=True)
        if command=="eval":
            p.add_argument("--tasks",default="mmlu-pro,piqa,mmmlu-de,gpqa")
            p.add_argument("--limit",type=int,default=50)
            p.add_argument("--max-context",type=int,default=4096)
            p.add_argument("--gpqa-csv")
            p.add_argument("--calibration")
            p.add_argument("--hybrid-initial")
            p.add_argument("--hybrid-checkpoint")
            p.add_argument("--hybrid-only",action="store_true")
            p.add_argument("--generation-configs",help="Comma-separated configuration names for prompt generation")
            p.add_argument("--benchmark-manifest",help="Pin datasets to a previous evaluation report")
            p.add_argument("--lm-test-windows",type=int,default=0)
            p.add_argument("--lm-seq-len",type=int,default=128)
            p.add_argument("--generate",type=int,default=96)
            p.add_argument("--prompt",default="A robot must move a fragile glass across a table without breaking it. Explain three steps and why each is necessary.")
        else:
            p.add_argument("--steps",type=int,default=128)
            p.add_argument("--train-windows",type=int,default=128)
            p.add_argument("--val-windows",type=int,default=16)
            p.add_argument("--seq-len",type=int,default=64)
            p.add_argument("--eval-every",type=int,default=16)
            p.add_argument("--lr",type=float,default=.02)
            p.add_argument("--nll-weight",type=float,default=.1)
    args=parser.parse_args()
    if args.threads<1 or args.threshold<0 or args.cap<=0:
        parser.error("Invalid settings")
    if args.command=="eval":
        if args.limit<1 or args.max_context<2 or args.generate<0 or args.lm_test_windows<0 or args.lm_seq_len<2:
            parser.error("Invalid evaluation budget")
        return run_eval(args)
    if min(args.steps,args.train_windows,args.val_windows,args.eval_every)<1 or args.seq_len<2 or args.lr<=0 or args.nll_weight<0:
        parser.error("Invalid training budget")
    return run_train(args)


if __name__=="__main__":
    main()
