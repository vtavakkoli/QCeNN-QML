"""Experimental hybrid replacement of one pretrained MLP, with matched controls."""
import argparse
import copy
import json
import re
import transformers
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from qcenn_qml.quantum_mlp_v720 import QuantumMLP, Skip
from run_qcenn_v700 import prompt_ids, sha, split, write

VERSION = "qcenn-v7.2-hybrid"
MODELS = {
    "smol": ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
    "qwen": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
}


def load(model, revision, device):
    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    precision = "dtype" if tuple(map(int, transformers.__version__.split(".")[:2])) >= (4, 56) else "torch_dtype"
    lm = AutoModelForCausalLM.from_pretrained(model, revision=revision, **{precision: dtype})
    return lm.to(device).eval().requires_grad_(False), tok


def data(rows, tok, context, max_answer, device):
    for prompt, answer in rows:
        prefix = prompt_ids(tok, prompt)[-context:]
        reply = (tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id])[:max_answer]
        stream = torch.tensor([prefix + reply[:-1]], device=device)
        yield stream, torch.tensor(reply, device=device)


@torch.no_grad()
def capture(lm, index, sequences, budget):
    # A hook records normalized MLP input and the original residual update.
    # Sample the concatenated prompt and answer uniformly up to the position cap.
    inputs, targets = [], []
    def hook(module, args, output):
        n = output.shape[1]
        keep = torch.linspace(0, n-1, min(n, 96), device=output.device).long()
        inputs.append(args[0][0, keep].cpu())
        targets.append(output[0, keep].cpu())

    handle = lm.model.layers[index].mlp.register_forward_hook(hook)
    count = 0
    try:
        for i, (stream, _) in enumerate(sequences):
            lm.model(stream, use_cache=False)
            count += len(inputs[-1])
            if (i+1) % 128 == 0:
                print("CAPTURE", i+1, count, flush=True)
            if count >= budget:
                break
    finally:
        handle.remove()
    return tuple(torch.cat(rows)[:budget].to(device=lm.device, dtype=torch.float32)
                 for rows in (inputs, targets))


@torch.inference_mode()
def validation(lm, index, modules, sequences):
    block = lm.model.layers[index]
    original = block.mlp
    totals = {name: [0., 0.] for name in modules}
    n = 0
    try:
        for ids, gold in sequences:
            block.mlp = original
            hidden = lm.model(ids, use_cache=False).last_hidden_state[0, -len(gold):]
            teacher = lm.lm_head(hidden).float().log_softmax(-1)
            n += len(gold)
            for name, module in modules.items():
                if name == "native":
                    logp = teacher
                else:
                    block.mlp = module
                    h = lm.model(ids, use_cache=False).last_hidden_state[0, -len(gold):]
                    logp = lm.lm_head(h).float().log_softmax(-1)
                totals[name][0] += F.nll_loss(logp, gold, reduction="sum").item()
                totals[name][1] += (teacher.exp() * (teacher - logp)).sum().item()
    finally:
        block.mlp = original
    return {k: dict(n=n, nll=v[0]/n, kl=v[1]/n) for k,v in totals.items()}


CHECKS = (
    "Why does a metal spoon feel colder than wood?",
    "Explain what a dictionary is for in a single sentence.",
    "How can I keep an ice cube from melting quickly?",
)


def collapsed(text):
    words = re.findall(r"\w+", text.lower())
    spans = [tuple(words[i:i+8]) for i in range(len(words)-7)]
    return (len(set(words)) < 3 or len(spans) != len(set(spans))
            or bool(re.search(r"([^\w\s])\1{5,}", text))
            or bool(re.search(r"(.{2,24})\1{4,}", text)))


def check_generation(lm, tok, layer, replacement):
    block = lm.model.layers[layer]
    original = block.mlp
    block.mlp = replacement
    try:
        replies = [generate(lm, tok, question, 48) for question in CHECKS]
    finally:
        block.mlp = original
    return dict(prompts=CHECKS, replies=replies,
                passed=len(set(replies)) == len(replies) and not any(map(collapsed, replies)))


def fit(a):
    torch.manual_seed(a.seed)
    model, revision = MODELS[a.base]
    if a.local_model:
        model, revision = str(a.local_model.resolve()), None
    train, valid = split(a.chat_file, a.examples, a.validation, a.seed)
    lm, tok = load(model, revision, a.device)
    if not 0 <= a.layer < len(lm.model.layers):
        raise ValueError("Invalid MLP layer")
    a.run.mkdir(parents=True, exist_ok=False)
    def sequences(rows):
        return data(rows, tok, a.context, a.max_answer, a.device)
    x, y = capture(lm, a.layer, sequences(train), a.tokens)
    print("FIT", a.layer, len(x), flush=True)
    quantum = QuantumMLP(lm.config.hidden_size).to(a.device).eval()
    quantum.fit(x, y, a.ridge)
    classical = copy.deepcopy(quantum)
    classical.classical = True
    classical.fit(x, y, a.ridge)
    n = len(x)
    del x, y
    metrics = validation(lm, a.layer, dict(native=None, skip=Skip(), classical=classical,
                                          quantum=quantum), sequences(valid))
    state = dict(version=VERSION, model=model, revision=revision, layer=a.layer,
                 quantum=quantum.state_dict(), classical=classical.state_dict())
    torch.save(state, a.run/"student.pt")
    q = metrics["quantum"]
    delta = q["nll"] - metrics["native"]["nll"]
    passed = delta <= 0.1 and q["kl"] <= 0.15 and q["kl"] < metrics["skip"]["kl"]
    check = check_generation(lm, tok, a.layer, quantum)
    report = dict(version=VERSION, args=vars(a), model=model, revision=revision,
                  torch_version=torch.__version__, transformers_version=transformers.__version__,
                  generation=check, eligible=passed and check["passed"],
                  fitted_tokens=n, data_sha256=sha(a.chat_file), validation=metrics,
                  delta_nll=delta, fidelity_passed=passed, checkpoint_sha256=sha(a.run/"student.pt"))
    write(a.run/"report.json", report)
    print("VALIDATION", a.layer, metrics, "eligible", report["eligible"], flush=True)


def restore(run, device, control="quantum"):
    report = json.loads((run/"report.json").read_text())
    path = run/"student.pt"
    if sha(path) != report["checkpoint_sha256"]:
        raise ValueError("Checkpoint mismatch")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["version"] != VERSION:
        raise ValueError("Unexpected checkpoint version")
    lm, tok = load(state["model"], state["revision"], device)
    if control != "native":
        if control == "skip":
            module = Skip()
        else:
            module = QuantumMLP(lm.config.hidden_size, classical=control == "classical")
            module.load_state_dict(state[control])
        lm.model.layers[state["layer"]].mlp = module.to(device).eval()
    return lm, tok


@torch.inference_mode()
def generate(lm, tok, prompt, length):
    ids = torch.tensor([prompt_ids(tok, prompt)], device=lm.device)
    outputs = lm.generate(ids, attention_mask=torch.ones_like(ids), use_cache=True, do_sample=False,
                          max_new_tokens=length, pad_token_id=tok.eos_token_id)
    return tok.decode(outputs[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "generate"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--base", choices=MODELS, default="smol")
    parser.add_argument("--local-model", type=Path)
    parser.add_argument("--chat-file", type=Path)
    parser.add_argument("--layer", type=int, default=20)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=720)
    for name, default in [("tokens", 65536), ("examples", 1024), ("validation", 64),
                          ("context", 512), ("max-answer", 32), ("threads", 2),
                          ("new-tokens", 64), ("shots", 4096)]:
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--control", choices=["quantum", "native", "skip", "classical"], default="quantum")
    parser.add_argument("--engine", choices=["exact", "aer"], default="exact")
    parser.add_argument("--prompt", default="Explain quantum computing in simple words.")
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    if any(v <= 0 for k,v in vars(a).items() if isinstance(v, (int,float)) and k not in ("layer","seed")):
        parser.error("Sizes and ridge must be positive")
    torch.set_num_threads(a.threads)
    if a.action == "fit":
        if not a.chat_file or a.engine != "exact" or a.control != "quantum":
            parser.error("fit needs --chat-file and computes all controls using exact simulation")
        fit(a)
        return
    lm, tok = restore(a.run, a.device, a.control)
    trace = []
    if a.engine == "aer":
        if a.control != "quantum":
            parser.error("Aer applies to the quantum replacement")
        module = next(m for m in lm.modules() if isinstance(m, QuantumMLP))
        module.measurement = (a.shots, a.seed, a.threads)
        trace = module.traces
    text = generate(lm, tok, a.prompt, a.new_tokens)
    print(text)
    if collapsed(text):
        print("DEGENERATE_OUTPUT", flush=True)
    write(a.output or a.run/f"{a.control}-{a.engine}.json",
          dict(version=VERSION, args=vars(a), checkpoint_sha256=sha(a.run/"student.pt"),
               text=text, degenerate=collapsed(text), measured_calls=len(trace), trace=trace))


if __name__ == "__main__":
    main()
