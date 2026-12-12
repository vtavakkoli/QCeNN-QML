"""Train, run and evaluate the V8.6 bounded sentence model."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import math
import argparse
import os
import tempfile
import zipfile
import torch
from tokenizers import Tokenizer
from qcenn_qml.sentence_v860 import SentenceDenoiser, VERSION, alphabet


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False)+"\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ids(tok, text):
    return tok.encode(text.strip(), add_special_tokens=False).ids


def pad(rows, device):
    width = max(map(len,rows))
    return torch.tensor([row+[-1]*(width-len(row)) for row in rows],device=device)


def as_batch(rows, tok, eos, device):
    return pad([ids(tok,r["prompt"]) for r in rows],device), pad(
        [ids(tok,r["answer"])+[eos] for r in rows],device)


def expand(y, width):
    if y.size(1) > width:
        raise ValueError("Answer exceeds training block length")
    return torch.nn.functional.pad(y,(0,width-y.size(1)),value=-1)


def train(a):
    from v860_sentence_data import corpus
    torch.manual_seed(a.seed)
    if a.tokenizer:
        tok = Tokenizer.from_file(str(a.tokenizer))
    else:
        from huggingface_hub import hf_hub_download
        tok = Tokenizer.from_file(hf_hub_download("HuggingFaceTB/SmolLM2-135M-Instruct",
               "tokenizer.json",revision="12fd25f77366fa6b3b4b768ec3050bf629380bac"))
    eos = tok.token_to_id("<|im_end|>")
    if eos is None:
        raise ValueError("Expected the SmolLM2 Instruct tokenizer")
    rows = corpus()
    tr = [r for r in rows if r["split"]=="train"]
    va = [r for r in rows if r["split"]=="validation"]
    config = alphabet([ids(tok,r["prompt"]) for r in tr],
                      [ids(tok,r["answer"])+[eos] for r in tr],eos)
    model = SentenceDenoiser(**config).to(a.device)
    x,y = as_batch(tr,tok,eos,a.device)
    vx,vy = as_batch(va,tok,eos,a.device)
    vy = expand(vy,model.block)
    a.run.mkdir(parents=True,exist_ok=False)
    tok.save(str(a.run/"tokenizer.json"))
    opt = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=.003)
    report = dict(version=VERSION, status="RUNNING", config=config, seed=a.seed,
                  steps=a.steps, batch=a.batch, lr=a.lr, interval=a.interval,
                  device=a.device, counts=dict(Counter(r["split"] for r in rows)),
                  parameters=sum(p.numel() for p in model.parameters()),
                  tokenizer_sha256=sha(a.run/"tokenizer.json"),
                  corpus_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
                  history=[], selection="Minimum validation NLL with all answer slots masked")
    best=math.inf
    for step in range(1,a.steps+1):
        ix = torch.randint(len(y),(a.batch,),device=a.device)
        xb,yb=x[ix],y[ix]
        noise=torch.rand(len(yb),1,device=a.device)
        visible=yb.masked_fill(torch.rand(yb.shape,device=a.device)<noise,-1)
        visible[:max(1,3*a.batch//8)]=-1
        opt.zero_grad(set_to_none=True)
        loss=model.loss(xb,yb,visible)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step%a.interval==0 or step==a.steps:
            with torch.no_grad():
                nll=float(model.loss(vx,vy,torch.full_like(vy,-1)))
                pred=model.generate(vx)
                hits=int(((pred==vy)|(vy<0)).all(1).sum())
            print("V860_SENTENCE",a.seed,step,round(nll,6),hits,len(vy),flush=True)
            report["history"].append(dict(step=step,val_nll=nll,exact=hits))
            if nll < best:
                best=nll
                report.update(best_step=step,validation_nll=best)
                torch.save(model.state_dict(),a.run/"candidate.pt")
                report["checkpoint_sha256"]=sha(a.run/"candidate.pt")
            save(a.run/"training.json",report)
    report["status"]="COMPLETE"
    save(a.run/"training.json",report)


def load(run, device):
    report = json.loads((run/"training.json").read_text())
    if report["version"] != VERSION or report["status"] != "COMPLETE":
        raise ValueError("Expected a complete V8.6 sentence checkpoint")
    for filename, key in [("candidate.pt","checkpoint_sha256"),("tokenizer.json","tokenizer_sha256")]:
        if sha(run/filename) != report[key]:
            raise ValueError(f"Checksum mismatch for {filename}")
    model = SentenceDenoiser(**report["config"])
    model.load_state_dict(torch.load(run/"candidate.pt", weights_only=True, map_location="cpu"))
    return model.eval().to(device), Tokenizer.from_file(str(run/"tokenizer.json")), report


DEFAULT_ROOT = Path("results/v860-sentences")
ARCHIVE = "QCeNN-V860-Sentences.zip"
ARCHIVE_SHA256 = "a42dd2bf48c354f4d948efc4c543b48d4a10143061c69684584646940faa30a2"
REQUIRED = ("training.json", "candidate.pt", "tokenizer.json")


def checkpoint_dir(root):
    """Accept the run, its model directory, or one redundant ZIP folder."""
    candidates = [root/"model", root, root/"v860-sentences/model"]
    if root == DEFAULT_ROOT:
        candidates.extend([Path("v860-sentences/model"),
                           Path("QCeNN-V860-Sentences/v860-sentences/model"),
                           Path("results/QCeNN-V860-Sentences/v860-sentences/model")])
    for path in candidates:
        missing = [name for name in REQUIRED if not (path/name).is_file()]
        if not missing:
            return path
        if len(missing) != len(REQUIRED):
            raise ValueError(f"Incomplete checkpoint at {path}, missing {', '.join(missing)}. "
                             "Set V860_SENTENCE_RUN to a complete run or a fresh setup directory.")
    return None


def previous_tokenizer():
    paths = [Path(os.environ.get("V850_CACHE") or "results/v830-composition-cache")]
    if os.environ.get("V850_RUN"):
        paths.append(Path(os.environ["V850_RUN"]))
    paths.extend(sorted(Path("results/v850-composition").glob("*-q*-s*")))
    for path in paths:
        tok = path/"tokenizer/tokenizer.json"
        if tok.is_file():
            return tok
    raise ValueError("No previous tokenizer found. Supply --tokenizer PATH/to/tokenizer.json "
                     f"or copy {ARCHIVE} to the repository root.")


def setup(a):
    existing = checkpoint_dir(a.run)
    if existing is not None:
        load(existing, "cpu")
        print("READY", existing)
        return
    target = a.run/"model"
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"Refusing to overwrite {target}. Set V860_SENTENCE_RUN to a fresh path.")
    archive = a.archive or next((p for p in (Path(ARCHIVE), Path("results")/ARCHIVE)
                                 if p.is_file()), None)
    if archive is None and not a.train_if_missing:
        raise ValueError(f"Copy {ARCHIVE} to the repository root, use --archive PATH, "
                         "or pass --train-if-missing to train seed 861 offline.")
    a.run.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.run) as tmp:
        stage = Path(tmp)/"v860-sentences/model"
        if archive is not None:
            # Hash the same bytes that will be unpacked, before reading any members.
            import io
            data = archive.read_bytes()
            if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
                raise ValueError(f"Checksum mismatch for {archive}. Use the original {ARCHIVE}.")
            with zipfile.ZipFile(io.BytesIO(data)) as package:
                package.extractall(tmp)
            print("VERIFIED", archive)
        else:
            tokenizer = a.tokenizer or previous_tokenizer()
            tok = Tokenizer.from_file(str(tokenizer))
            if tok.get_vocab_size() != 49152 or tok.token_to_id("<|im_end|>") != 2:
                raise ValueError(f"Expected a SmolLM2 Instruct tokenizer at {tokenizer}")
            print("TRAINING seed 861 with local tokenizer", tokenizer, flush=True)
            train(argparse.Namespace(run=stage, tokenizer=tokenizer, seed=861, device="cpu",
                                     steps=2000, batch=64, lr=.025, interval=100))
        load(stage, "cpu")
        stage.rename(target)
    print("READY", target)


def select(root):
    import shutil
    trials = {}
    for seed in [860,861,862]:
        path = root/f"sentence-{seed}"
        _, _, meta = load(path,"cpu")
        signature = tuple(meta[k] for k in ("corpus_sha256","tokenizer_sha256","config","steps","batch","interval","lr"))
        if seed==860:
            expected=signature
        if signature != expected or meta["seed"] != seed or not math.isfinite(meta["validation_nll"]):
            raise ValueError("Mismatched trials")
        trials[path.name] = {k:meta[k] for k in ("validation_nll","best_step","checkpoint_sha256")}
    winner = min(trials,key=lambda name:trials[name]["validation_nll"])
    shutil.copytree(root/winner,root/"model")
    save(root/"selection.json",dict(selected=winner,trials=trials,metric="validation_nll"))
    print("SELECTED",winner)


def decode(tok, row, eos):
    row = row.tolist()
    stopped = eos in row
    if stopped:
        row=row[:row.index(eos)]
    return dict(text=tok.decode(row),token_ids=row,finish="eos" if stopped else "length")


def evaluation_panels(meta):
    from v860_sentence_data import corpus
    rows=corpus()
    if meta["corpus_sha256"] != hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest():
        raise ValueError("Corpus changed")
    tr={r["answer"] for r in rows if r["split"]=="train"}
    panels = {"novel":[], "rephrased":[], "transfer":[]}
    for r in rows:
        if r["split"] == "test":
            panels["rephrased" if r["answer"] in tr else "novel"].append(r)
        elif r["split"] == "transfer":
            panels["transfer"].append(r)
    return panels


@torch.no_grad()
def evaluate(a):
    model,tok,meta=load(a.run,a.device)
    panels=evaluation_panels(meta)
    report = dict(version=VERSION,checkpoint_sha256=meta["checkpoint_sha256"],
                  seed=a.seed,rounds=a.rounds,repeats=a.repeats,results={})
    for panel, examples in panels.items():
        x,y = as_batch(examples,tok,model.eos,a.device)
        y=expand(y,model.block)
        report["results"][panel]={}
        for engine, repeats in [("mode",1),("sample",a.repeats),("blind",1)]:
            records=[]
            for k in range(repeats):
                inputs=torch.full_like(x,-1) if engine=="blind" else x
                out=model.generate(inputs,"sample" if engine=="sample" else "mode",a.rounds,a.seed+k)
                hits=((out==y)|(y<0)).all(1).tolist()
                for r,generated,hit in zip(examples,out,hits):
                    records.append(dict(**r,**decode(tok,generated,model.eos),exact=hit,repeat=k))
            correct=sum(r["exact"] for r in records)
            summary=dict(correct=correct,total=len(records),rate=correct/len(records),
                         eos=sum(r["finish"]=="eos" for r in records),
                         punctuated=sum(r["text"].endswith((".","!","?")) for r in records))
            report["results"][panel][engine]=dict(**summary,rows=records)
            print(panel,engine,summary)
    report["status"]="COMPLETE_DIAGNOSTIC"
    save(a.run/"evaluation.json",report)


def generate(a):
    model,tok,meta=load(a.run,a.device)
    row=ids(tok,a.prompt)
    if not row:
        raise ValueError("Provide a nonempty prompt")
    x=pad([row],a.device)
    trace=[]
    if a.engine=="aer":
        y,trace=model.aer_generate(x,a.shots,a.rounds,a.seed,a.threads)
    else:
        y=model.generate(x,a.engine,a.rounds,a.seed)
    result=decode(tok,y[0],model.eos)
    unknown=[tok.id_to_token(t) for t in row if t not in model.vocab]
    if unknown:
        import sys
        print("Unseen tokens ignored by angle embeddings",unknown,file=sys.stderr)
    print(result["text"])
    print("FINISH",result["finish"],"tokens",len(result["token_ids"]),"engine",a.engine)
    if a.output:
        save(a.output,dict(**result,prompt=a.prompt,engine=a.engine,seed=a.seed,rounds=a.rounds,
             checkpoint_sha256=meta["checkpoint_sha256"],unknown=unknown,trace=trace,
             shots=a.shots if trace else None))


def aer_evaluate(a):
    model,tok,meta=load(a.run,a.device)
    panels=evaluation_panels(meta)
    report=dict(version=VERSION,checkpoint_sha256=meta["checkpoint_sha256"],shots=a.shots,
                seed=a.seed,rounds=a.rounds,qubits=model.bits+2,results={})
    for panel,examples in panels.items():
        rows=[]
        for i,r in enumerate(examples):
            x=pad([ids(tok,r["prompt"])],a.device)
            out,trace=model.aer_generate(x,a.shots,a.rounds,a.seed+i,a.threads)
            answer=decode(tok,out[0],model.eos)
            hit=answer["finish"]=="eos" and answer["token_ids"]==ids(tok,r["answer"])
            rows.append(dict(prompt=r["prompt"],answer=r["answer"],**answer,exact=hit,
                             seed=a.seed+i, circuits=len(trace)))
            if (i+1)%10==0:
                print("AER",panel,i+1,flush=True)
        result=dict(correct=sum(r["exact"] for r in rows),total=len(rows),
                    eos=sum(r["finish"]=="eos" for r in rows),rows=rows)
        report["results"][panel]=result
        print(panel,result["correct"],result["total"],flush=True)
    report["status"]="COMPLETE_DIAGNOSTIC"
    save(a.run/f"aer-{a.shots}.json",report)


@torch.no_grad()
def verify(a):
    from qiskit import qpy
    from qiskit.quantum_info import Statevector
    import qiskit
    import qiskit_aer
    model,tok,meta=load(a.run,"cpu")
    x=pad([ids(tok,a.prompt)],"cpu")
    y=torch.full((1,model.block),-1)
    actual=model.generate(x,rounds=a.rounds,seed=a.seed)
    errors=[]
    for stage in range(2):
        probs=model.probabilities(model.angles(x,y))[0].numpy()
        for j in range(model.block):
            if y[0,j]>=0:
                continue
            qc=model.circuit(x,y,j,measure=False)
            state=Statevector.from_instruction(qc)
            marginal=state.probabilities(list(reversed(range(2,model.bits+2))))
            errors.append(float(abs(marginal-probs[j]).max()))
        y[:,::2]=actual[:,::2]
    y.fill_(-1)
    for name,native in [("address",False),("native",True)]:
        with (a.run/(name+".qpy")).open("wb") as out:
            qpy.dump(model.circuit(x,y,1,native=native),out)
    measured,trace=model.aer_generate(x,a.shots,a.rounds,a.seed,a.threads)
    ok=max(errors)<1e-5
    report=dict(status="PASSED" if ok else "FAILED",version=VERSION,torch=torch.__version__,
                qiskit=qiskit.__version__,aer=qiskit_aer.__version__,prompt=a.prompt,
                checkpoint_sha256=meta["checkpoint_sha256"],qubits=model.bits+2,
                native_export_qubits=model.bits+18,native_status="EXPORTED_ONLY",
                verified_marginals=len(errors),max_abs_error=max(errors),tolerance=1e-5,
                shots=a.shots,seed=a.seed,rounds=a.rounds,mode=decode(tok,actual[0],model.eos),
                measured=decode(tok,measured[0],model.eos),trace=trace)
    save(a.run/"verify.json",report)
    print(report["status"],"marginal error",max(errors),"Aer",report["measured"]["text"])
    if not ok:
        raise RuntimeError("Statevector disagrees with tensor contraction")


def positive(s):
    v=int(s)
    if v<1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return v


def main():
    parser=argparse.ArgumentParser(description="V8.6 bounded English sentence generation")
    actions=parser.add_subparsers(dest="action",required=True)
    installer = actions.add_parser("setup", help="Check, install or locally train V8.6")
    installer.add_argument("--run", type=Path, required=True)
    installer.add_argument("--archive", type=Path)
    installer.add_argument("--train-if-missing", action="store_true")
    installer.add_argument("--tokenizer", type=Path)
    installer.set_defaults(threads=1)
    for name in ("train","select","generate","evaluate","verify","aer-evaluate"):
        p=actions.add_parser(name)
        p.add_argument("--run",type=Path,required=True)
        if name=="select":
            continue
        p.add_argument("--threads",type=positive,default=1)
        p.add_argument("--seed",type=int,default=860)
        if name not in ("verify","aer-evaluate"):
            p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
        if name=="train":
            p.add_argument("--tokenizer",type=Path)
            p.add_argument("--steps",type=positive,default=2000)
            p.add_argument("--interval",type=positive,default=100)
            p.add_argument("--batch",type=positive,default=64)
            p.add_argument("--lr",type=float,default=.025)
            continue
        p.add_argument("--rounds",type=positive,default=4)
        if name=="evaluate":
            p.add_argument("--repeats",type=positive,default=8)
            continue
        p.add_argument("--shots",type=positive,default=256)
        if name=="aer-evaluate":
            p.set_defaults(device="cpu")
            continue
        p.add_argument("--prompt",required=name=="generate",
                       default="Write a short sentence about a cat near a river.")
        if name=="generate":
            p.add_argument("--engine",choices=("mode","sample","aer"),default="mode")
            p.add_argument("--output",type=Path)
    a=parser.parse_args()
    if a.action=="train" and (not math.isfinite(a.lr) or a.lr<=0):
        parser.error("--lr must be finite and positive")
    if a.action=="select":
        return select(a.run)
    torch.set_num_threads(a.threads)
    if a.action == "train":
        return train(a)
    try:
        if a.action == "setup":
            return setup(a)
        path = checkpoint_dir(a.run)
        if path is None:
            parser.error(f"No V8.6 sentence checkpoint at {a.run}/model or {a.run}. "
                         f"Copy {ARCHIVE} to the repository root and run "
                         "'bash scripts/v860_sentence.sh setup', or set V860_SENTENCE_RUN "
                         "to the folder containing training.json, candidate.pt and tokenizer.json.")
        a.run = path
        return {"generate":generate,"evaluate":evaluate,
                "aer-evaluate":aer_evaluate,"verify":verify}[a.action](a)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
