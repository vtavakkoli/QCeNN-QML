# QCeNN V6.8 response decoder

V6.8 adds a trainable RY angle for every output prefix and five banks of token-conditioned rotations. They cover the previous token, the two preceding tokens individually, positions 4–8, and older history. A fixed inverse-square-root distance weight scales each contribution. The compiler combines commuting rotations before synthesis. The inherited 24-block memory controls additional output rotations. Tokenization, gate binding, fitting with AdamW and terminal-count decoding are classical operations.

The tree starts from smoothed training token counts. The most frequent training input tokens receive additional rotations. Every token remains in the output vocabulary. With 248,077 token IDs, a six-wire memory and 16,384 bank entries, the full circuit uses 25 logical qubits. The full tree adds substantial synthesis and execution cost. Exact simulation evaluates only the paths needed for the requested probabilities or draws. Aer uses full circuits with terminal measurements.

## Run on LRZ

Run from the repository root in the existing QCeNN environment. Use a fresh output directory. Set BASE to a selected V6.6.1 or V6.6.3 checkpoint. Training transfers the memory parameters, initializes a new output tree and fits the circuit on complete replies. The examples below use one visible GPU, with CPU inference for fast diagnostics.

```bash
export PYTHONPATH=src:scripts
PY=.venv-qcenn/bin/python
BASE=results/qcenn-v661-refined
OUT=results/qcenn-v680-chat

"$PY" -u scripts/refine_qcenn_v660.py --base "$BASE" --v68 --from-chat \
  --output "$OUT" --context 64 --examples 4096 --validation 256 \
  --bank-size 16384 --steps 8192 --batch 128 --eval-interval 512 \
  --lr 0.0005 --rotation-lr 0.003 --seed 680 --device cuda:0

"$PY" -u scripts/run_qcenn_v660.py generate --run "$OUT" --engine exact \
  --prompt 'Explain a qubit in one short sentence.' --top-k 1 --min-new-tokens 0 \
  --new-tokens 24 --shots 1024 --seed 12345 --threads 4 \
  --trace-output results/v680-sentence.json

"$PY" -u scripts/run_qcenn_v660.py eval --run "$OUT" --engine exact \
  --task piqa --limit 50 --threads 4 --output results/v680-piqa
```

These budgets are starting points. Training resolves the Dolly revision and records it in the report. Pin it with --chat-revision for repeat runs. A local --chat-file accepts instruction, optional context and response fields. The first eight response tokens receive triple weight by default. Candidates must improve opening and total validation NLL with EOS binary loss at or below baseline. The checkpoint with lowest eligible opening NLL is selected. Validation then generates up to 24 tokens for eight validation prompts with a common seed. No alphabetic text, or an identical response across at least four prompts, produces GENERATION_COLLAPSED and retains candidate.pt for inspection. Inspect generation_check.samples even on a passing run. These checks miss grammatical and factual errors.

## Reproduce the controlled recall check

This run uses the tokenizer from BASE and initializes fresh circuit parameters. Each definition appears with multiple phrasings. The split holds out wording and reuses facts. The training command and the supplied CPU checkpoint use the same seed. The probe prompt template differs from all training templates.

```bash
"$PY" examples/v680_definitions.py > results/v680-definitions.jsonl
OUT=results/qcenn-v680-definitions
"$PY" -u scripts/refine_qcenn_v660.py --base "$BASE" --initialize --v68 --from-chat \
  --chat-file results/v680-definitions.jsonl --output "$OUT" --device cpu --threads 1 \
  --context 48 --examples 116 --validation 12 --steps 512 --batch 64 \
  --eval-interval 128 --lr 0.002 --rotation-lr 0.012 --seed 7

"$PY" -u scripts/run_qcenn_v660.py generate --run "$OUT" --engine exact \
  --prompt 'Explain a qubit in one short sentence.' --top-k 1 --min-new-tokens 0 \
  --new-tokens 24 --shots 1024 --seed 12345 --threads 1
```

The seeded CPU model reproduced 8 of 8 known definitions using this wording. A separate small Dolly comparison used a common randomly initialized six-wire memory, 512 training and 32 validation conversations, 512 steps, context 64, batch 64 and seed 680. The selected V6.6.3 and V6.8 validation NLLs were 8.976 and 8.332 respectively. The V6.8 Dolly model returned "1." on all eight definition prompts. General instruction following remains an open problem. The comparison used ideal conditional simulation. Full-width Aer testing and LRZ checkpoint comparisons are separate experiments.

Source-available under the QCeNN-QML non-commercial research and paid commercial license. See LICENSE, NOTICE.md and CITATION.cff for attribution and citation requirements.
