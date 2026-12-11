# QCeNN V6.6 measured generation and exact diagnostics

The reported generation emitted ` section`, then `<|im_start|>`, then stopped at `<|im_end|>`. The trace estimated EOS probability at 12.8–13.2% over those steps. V6.6.1 adds a measured chat decoding policy and a separate warm-start training path. The policy changes which measured tokens the host can select. The warm-start path can change the circuit distribution itself.

Every measured step binds the rolling token history into the existing 24-layer circuit and runs terminal measurements in Aer. The host tokenizes, compiles, aggregates shot counts and selects the next token. Training fits gate parameters using PyTorch. The frozen checkpoint runs independently of the teacher.

## Train reply openings at the generation context

The V6.6.2 checkpoint produced punctuation even with the prompt visible at context 48. V6.6.3 adds a stage-25 training mode that keeps the first assistant target even when its prefix is shorter than the training context. Short histories encode only their real tokens. The loss gives extra weight to the first eight response tokens and includes the natural EOS at the end of each response. This warm-start uses the base circuit checkpoint, its tokenizer and instruction/response text.

```bash
export PYTHONPATH=src:scripts
PY=.venv-qcenn/bin/python
BASE=results/qcenn-v661-refined
OUT=results/qcenn-v663-reply

"$PY" -u scripts/refine_qcenn_v660.py --base "$BASE" --from-chat \
  --output "$OUT" --context 48 --device cuda:0 \
  --steps 4096 --batch 64 --eval-interval 256
```

By default the corpus is Dolly with prompt-hash train and validation splits. The report records the resolved dataset revision. Use `--chat-revision` for a pinned run or `--chat-file` for a local instruction/context/response JSONL. The selection gate requires improved total validation NLL and reply-opening NLL, with EOS log loss at or below baseline. The baseline uses the same prepared histories as the candidate. A passed gate supports a free-running sentence test at the new checkpoint's training context.

```bash
"$PY" -u scripts/run_qcenn_v660.py generate --run "$OUT" \
  --engine exact --threads 4 --prompt 'Explain a qubit in one short sentence.' \
  --min-new-tokens 0 --new-tokens 20 --shots 1024 \
  --trace-output results/v663-reply-sentence.json
```

Run the same diagnostic on several unseen prompts. An NLL improvement measures teacher-forced predictions. Coherence and instruction following must be inspected on generated responses.

## Fast generation and PIQA on LRZ

V6.6.2 adds `--engine exact`. It reuses the same circuit parameters and simulates conditional amplitudes on the memory register, avoiding a dense statevector over the output register. Its trace records simulator draws and zero circuit shots. Start with a low CPU thread count for this mode, or explicitly select a Torch CUDA device with `--exact-device cuda:0`.

```bash
export PYTHONPATH=src:scripts
PY=.venv-qcenn/bin/python
CANDIDATE=results/qcenn-v661-refined

"$PY" -u scripts/run_qcenn_v660.py generate --run "$CANDIDATE" \
  --engine exact --threads 4 --prompt 'Explain a qubit in one short sentence.' \
  --min-new-tokens 8 --new-tokens 20 --shots 1024 \
  --trace-output results/v662-exact-sentence.json

"$PY" -u scripts/run_qcenn_v660.py eval --run "$CANDIDATE" \
  --engine exact --task piqa --limit 50 --threads 4 \
  --output results/v662-exact-piqa-refined
```

In exact PIQA the highest mean continuation token log probability wins. The report also includes probabilities for the answer letters under the original letter prompt, which indicate why a finite shot budget may yield no votes. Run the same command with the base checkpoint and a separate output directory to compare on the same cohort. By default the checkpoint uses 16 tokens of rolling context in the reported LRZ run. Check the truncation fields when interpreting either protocol.

## Full-circuit checks on an A30

Use the GPU-enabled Aer environment for full-circuit timing and terminal shot evidence. Pin the process to one allocated GPU. Autoregressive token steps depend on the preceding tokens. Multiple GPUs are useful for independent prompts, seeds, or checkpoints.

```bash
CUDA_VISIBLE_DEVICES=0 "$PY" -c 'from qiskit_aer import AerSimulator; print(AerSimulator().available_devices())'

CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/run_qcenn_v660.py generate \
  --run "$CANDIDATE" --engine aer --aer-device GPU --threads 8 \
  --prompt 'Explain a qubit in one short sentence.' --new-tokens 1 \
  --shots 1024 --trace-output results/v662-a30-one-token.json
```

The measured command requires GPU support and checks the device reported by Aer. It prints circuit build and simulation times separately. Each independently launched command needs a distinct trace path.

## Reproduce the trace and test chat decoding

Set `RUN` to the completed run with `selection.json`, or its `standalone` directory. Run from the repository root on LRZ.

```bash
RUN=results/qcenn-v660-train/standalone
export PYTHONPATH=src:scripts
PY=.venv-qcenn/bin/python
PROMPT='Explain quantum computing in simple words.'

"$PY" -u scripts/run_qcenn_v660.py generate --run "$RUN" --threads 16 \
  --prompt "$PROMPT" --new-tokens 12 --decode raw --shots 1024 \
  --trace-output results/v661-raw.json

"$PY" -u scripts/run_qcenn_v660.py generate --run "$RUN" --threads 16 \
  --prompt "$PROMPT" --new-tokens 12 --decode chat --shots 1024 \
  --trace-output results/v661-chat.json
```

Use the original prompt and seed for a direct reproduction. `--decode raw --shots 1` retains single-shot selection. Raw generation with more shots draws from the full empirical distribution. Chat decoding excludes tokenizer special tokens, with EOS eligible after four emitted tokens by default. It draws from the eight highest-count eligible tokens at temperature 0.8. Set `--min-new-tokens 0` to allow immediate EOS. When no eligible token was measured, generation stops with `no_eligible_token`. JSON traces record the raw counts, observed EOS fraction, filtered shots, actual stop reason and circuit timings. Compare traces with matched checkpoint, prompt, context, shots and seed. The two histories can diverge after the first differing selection.

The default rolling context follows the checkpoint. Each token requires a fresh full-width circuit and may take substantially longer than a small smoke test. Use `--new-tokens 1` for the first check. The CLI reports circuit build and Aer execution separately. CPU statevector is the default. `--aer-device GPU` requires a GPU-enabled Aer build and a visible GPU.

## Refine the independent checkpoint

Prepare a new cache with the current V6.5 cache builder. Use the same tokenizer and context as the base checkpoint. Set `TEACHER` to the original verified QCeNN-24 teacher checkpoint. `--all-targets` includes each eligible assistant position, with EOS appearing naturally once per complete response.

```bash
CACHE=results/qcenn-v661-cache
CANDIDATE=results/qcenn-v661-refined
CONTEXT=$(jq -er .context "$RUN/cache.json")
TEACHER=results/qwen35-hybrid-20261203-211247/training/trained.pt

"$PY" -u scripts/run_qcenn_v650.py prepare --root "$CACHE" \
  --teacher-checkpoint "$TEACHER" --context "$CONTEXT" --all-targets \
  --examples 256 --validation 64 --device cuda:0

"$PY" -u scripts/refine_qcenn_v660.py --base "$RUN" --cache "$CACHE" \
  --output "$CANDIDATE" --device cuda:0 --steps 1024
```

Refinement starts from stage 25 and uses assistant-token NLL and binary EOS log loss. Candidate selection requires lower validation token NLL, EOS log loss at or below baseline, and average EOS probability on text positions at or below baseline. The report keeps the baseline, every validation check, cache identity and checkpoint hashes. A failed gate exits with `QUALITY_FAILED` and produces no selected checkpoint. A passed gate produces an inference directory usable as `--run "$CANDIDATE"`. Validation measures teacher-forced predictions. Run matched generation and held-out task checks to measure the effect on free-running responses.

## Run a measured task check

```bash
"$PY" -u scripts/run_qcenn_v660.py eval --run "$RUN" --task piqa \
  --limit 5 --output results/v661-piqa-smoke --threads 16 --shots 1024
```

Reuse the command with `--resume` after an interruption. Resumption checks the checkpoint, question cohort, seed, context, shot budget and backend before continuing. Use a distinct output directory for each candidate and cohort. Supported tasks are PIQA, MMLU-Pro, MMMLU-DE, MMLU-Redux-OK, C-Eval and SuperGPQA.

The task check scores observed answer-letter counts. Ties and zero-vote items count as abstentions in the accuracy denominator. Compare checkpoint accuracy, coverage and answer-shot fraction on identical item IDs, prompts, seeds and letter scoring. This protocol differs from V6.5 continuation-likelihood scoring. Full-width LRZ performance and generated-answer quality require measured runs on the real checkpoint.
