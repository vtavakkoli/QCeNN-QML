# QCeNN V6.6 measured Qwen decision and generation

V6.6 deploys the frozen stage-25 QCeNN decoder distilled from Qwen3.5-0.8B. It uses the existing 24-layer circuit model and fitted gate parameters. Classical tokenization and gate binding encode the prompt. A full circuit in Aer computes each next-token distribution. Classical terminal-count decoding makes the selection. Autoregressive generation binds the updated token history in a fresh circuit each time.

The measured entry point checks the independent final checkpoint and audits terminal readout. It samples full circuits on a CPU statevector simulator. Gate fitting still uses the V6.5 training pipeline. The default rolling context comes from the checkpoint. Full-vocabulary circuit simulation on LRZ needs separate timing and quality results.

## LRZ

Run from the checkout with a V6.5 result that contains its final checkpoint, or point at its verified standalone folder.

```bash
PYTHONPATH=src:scripts .venv-qcenn/bin/python -u scripts/run_qcenn_v660.py \
  generate --run results/qcenn-v650/standalone --threads 16 \
  --prompt 'Which planet is closest to the Sun?' --new-tokens 1
```

The measured FastEval protocol uses one circuit per question. It ranks the answer letters by their terminal vote counts. When no answer letter receives a vote or the top vote is tied, the item counts as an abstention and remains in the accuracy denominator. Reports include full token counts, answer coverage, and the fraction of all shots that voted for an answer. These are development diagnostics using a different scoring protocol from the V6.5 continuation-likelihood evaluation. For a paired performance comparison, use identical item IDs, prompts, and letter scoring for the reference model.

```bash
PYTHONPATH=src:scripts .venv-qcenn/bin/python -u scripts/run_qcenn_v660.py \
  eval --run results/qcenn-v650/standalone --task piqa --limit 50 \
  --output results/v660-piqa-50 --threads 16 --shots 1024
```

Supported tasks are MMLU-Pro, PIQA, MMMLU-DE, MMLU-Redux-OK, C-Eval, and SuperGPQA. Each process allocates a CPU simulator independently. Budget RAM by process and use distinct output directories for concurrent tasks.
