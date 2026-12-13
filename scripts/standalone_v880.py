"""Offline runner copied into the published model directory as run.py."""
import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--aer", action="store_true", help="Run 256-shot Aer simulation")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    from quantum_diffusion_v870 import QuantumDiffusion87
    from quantum_diffusion_v880 import Reranker
    from v880_qwen import Reference

    torch.set_num_threads(4)
    root = Path(__file__).resolve().parent
    config = json.loads((root / "qcenn.json").read_text())
    model = QuantumDiffusion87(config["tokens"], config["block"])
    model.load_state_dict(load_file(str(root / "quantum.safetensors")))
    rank = Reranker(model.double(), Tokenizer.from_file(str(root / "tokenizer.json")))
    gpu = torch.cuda.is_available()
    precision = "bf16" if gpu and torch.cuda.is_bf16_supported() else "fp32"
    ref = Reference(str(root / "qwen"), "cuda" if gpu else "cpu", precision)
    request = args.prompt + "\nPlease answer in one or two concise sentences."
    answers, _ = ref.propose(request, 3, 96, 12345)
    out = rank.rank(args.prompt, answers, ref.score(request, answers),
                    engine="aer" if args.aer else "mode", shots=256, threads=4, seed=12345)
    print(answers[out["predictions"]["hybrid"]])


if __name__ == "__main__":
    main()
