# QCeNN V8.8 | Qwen-guided 32-qubit diffusion reranking

V8.8 pairs the repository's frozen Qwen/Qwen3.5-0.8B reference with the existing V8.7 masked diffusion model. Qwen supplies language knowledge and proposes text. V8.7 scores candidate text using its own 49,152-token alphabet. The host combines the two scores. Qwen runs at inference time. This release adds a hybrid decision rule without training new weights.

## Run on qlm2

From QCeNN-QML, using the existing V8.7 setup and a Python environment with PyTorch, Transformers supporting Qwen3.5, tokenizers, huggingface_hub, safetensors, pyarrow, Qiskit and Aer installed, run the following.

```bash
git switch main
git pull --ff-only origin main
export PY=.venv-qcenn/bin/python
export V870_RUN=results/v870-32q
export V880_RUN=results/v880-qwen
bash scripts/v880.sh setup --train-if-missing
bash scripts/v880.sh generate --prompt 'why sky is blue?'
bash scripts/v880.sh verify
```

Setup checks the pinned Qwen files and stores their local path, the V8.7 path and its checkpoint hash. The default uses the Hugging Face cache or downloads about 1.75 GB. Use `setup --offline` to require cached Qwen files or `setup --qwen-dir /path/to/snapshot` for the pinned local directory. Rerun setup after moving the files. The option `--train-if-missing` only applies to the V8.7 checkpoint when neither its files nor its ZIP are present. It reuses the earlier SmolLM2 tokenizer. It never trains Qwen.

### FastEval-50

Each run uses 50 questions per task, 350 in total. The first run may download benchmark data from Hugging Face. An available CUDA device is used automatically for Qwen. Quantum contraction and Aer use the CPU. The defaults are BF16 and a 4,096-token context cap. For CPU-only or incompatible hardware use `--device cpu` or `--precision fp32` as appropriate.

```bash
mkdir -p logs
nohup bash -c '
  set -e
  bash scripts/v880.sh fast50 --threads 4
  bash scripts/v880.sh fast50 --threads 4 --scoring letter
' > logs/v880-fast50.log 2>&1 &
echo "PID=$!"
tail -f logs/v880-fast50.log
```

Inspect results and repeat the arithmetic checks with

```bash
for d in "$V880_RUN/fast50" "$V880_RUN/fast50-letter"; do
  jq '{status, failures, overall}' "$d/report.json"
  bash scripts/v880.sh audit --output "$d"
  cat "$d/summary.csv"
done
```

Task files are saved after every question. Reissue the same command after an interruption. Only matching settings, item hashes and dataset manifests resume. An unavailable task produces INCOMPLETE and a nonzero exit. No silently shortened aggregate is reported. Use a fresh `--output` when changing task sets or scoring. Use `--restart` only to replace existing results. A smaller smoke test is

```bash
bash scripts/v880.sh fast50 --task piqa --limit 5 --output results/v880-smoke
```

The audit reconstructs all bounded scores, winners, task totals, paired changes and the combined summary from the saved evidence. It does not rerun inference. The CSV gives numbers correct. An audit of the downloadable evidence works without the model weights.

### Prompt tests

```bash
bash scripts/v880.sh generate --prompt 'explain the future of worlds'
bash scripts/v880.sh generate --prompt 'What is capital city of France?'
bash scripts/v880.sh generate --engine aer --shots 256 --threads 4 \
  --prompt 'why sky is blue?' --output results/v880-qwen/sky-aer.json
```

By default the worker requests one or two concise sentences. Pass `--raw` to keep the original prompt alone. It asks for one greedy and two sampled Qwen proposals, removes duplicate and empty strings, and prefers EOS-complete proposals. If every proposal reaches the length limit it marks the result as length. Use `--new-tokens 192` or `--proposals 4` for longer responses or more alternatives. One distinct proposal leaves no decision to change. The final string is always one of the proposed answers. Read the output JSON to see alternatives, individual scores, whether Qwen and the hybrid differ, and the timing split.

## Scoring and interpretation

The reference is fixed at Qwen/Qwen3.5-0.8B revision 2fc06364715b967f1860aea9cf38778875588b17. Input strings are tokenized separately for Qwen and SmolLM2. No mapping between native token IDs is assumed.

* **Continuation** follows the repository's mean log-likelihood scoring of answer text. Qwen uses its own chat template with thinking disabled. PIQA uses the question plus Answer. Other tasks include the shuffled options. Prompt and option are encoded separately. Qwen shares its prompt cache across candidates, masks out right padding and includes the first answer token. The optional `--uncached` recomputes each option independently and can differ slightly in finite precision.
* **Letter** is a second diagnostic on the same questions. Qwen sees lettered options and is asked for the letter only. The scorer compares the likelihood of each valid letter. The quantum scorer still sees the actual options as candidate text. Keep the two protocols separate.
* **Quantum evidence** masks up to eight evenly spaced SmolLM2 tokens in each candidate one at a time. Within a 14-token block, other tokens stay visible, earlier blocks become history and later blocks are hidden. The same candidate is evaluated with and without the prompt. No gold answer is supplied to the scorer.
* Each 32-qubit output has four groups of four bits. The marginal probability that each group matches the masked token is mixed with 1% uniform mass over its legal digits (12 in the leading group, 16 elsewhere). The mean log probability over groups and positions yields the candidate score. This tolerates sparse shot counts. The separate v870_joint diagnostic uses exact joint token probabilities at the same positions. Neither statistic is a new V8.7 text-generation accuracy.
* **Default rule.** With Qwen log score Q, conditional score D and prompt-blind score B, use `Q + 0.10 * tanh(2 * (D - B))`. The bound limits the correction to 0.10 nats per option. Qwen margins larger than 0.20 cannot flip. Weight zero recovers the Qwen reference. All weights and the position budget are fixed across tasks.
* **Centered diagnostic.** Subtract the candidate-set mean of D minus B before applying tanh. This was added after noticing saturation on the first five continuation tasks. Treat the results as exploratory. Use `--decision centered` for interactive generation. Both rules are included in FastEval. No rule is selected per question using the label.
* **Controls.** The quantum-only, joint, blind and shuffled columns use the frozen V8.7 component without the Qwen reference score. In the shuffled hybrid control only the quantum input question changes. Qwen continues seeing the correct question. Joint probabilities and the extra controls are computed in exact mode. A decision change between two wrong answers is counted separately from a gain or loss.

The default mode and both benchmark protocols use CPU tensor contraction of the 32-wire circuit. The Aer generation mode instead measures all 16 output wires for each masked position. Three candidates, eight positions and two prompt conditions require 48 circuits, or 12,288 shot outcomes at 256 shots. The circuit uses eight memory, four contextual, four diffusion and sixteen native output wires. Qwen's own forward pass is classical throughout. Verification compares full output distributions and all four measured events with independent Aer matrix product state simulation. It writes verify.json and masked-token.qpy under V880_RUN.

## Reproducibility

```bash
PYTHONPATH=src:scripts:examples "$PY" -m pytest -q \
  tests/test_qcenn_v860.py tests/test_sentence_v860.py \
  tests/test_qcenn_v870.py tests/test_qcenn_v880.py
```

The reported run used CPU BF16 Qwen, PyTorch 2.10.0+cpu, Transformers 5.25.1, tokenizers 0.23.3, pyarrow 26.0.1, Qiskit 2.6.1 and qiskit-aer 0.18.2. The V8.7 checkpoint SHA-256 was 4b1fb22becef5030c833549e976a060a558725dc4ce79c0b8f200772dabb78fb. Option order and sampling use the existing get_task implementation with seed 12345. Dataset commits and hashes are recorded in each task file. For the release run Qwen scores were cached first and joined to the quantum scores after verifying the question, option order and item hashes. No held-out answers were used for training. Runtime in replay reports includes waiting for reference scores and cannot be used as a throughput comparison. The package excludes the Qwen weights and benchmark question text.

## Local results

Numbers are correct choices. Both protocols use the same 350 item hashes. The quantum-only column uses the nibble score without Qwen. Qwen-C and V8.8-C use continuation likelihood. Qwen-L and V8.8-L use answer-letter likelihood.

| Task | N | Quantum only | Qwen-C | V8.8-C | Qwen-L | V8.8-L |
|---|---:|---:|---:|---:|---:|---:|
| piqa | 50 | 31 | 31 | 31 | 24 | 24 |
| mmmlu-de | 50 | 19 | 14 | 14 | 23 | 25 |
| mmlu-redux-ok | 50 | 16 | 13 | 13 | 22 | 22 |
| ceval | 50 | 20 | 13 | 13 | 29 | 30 |
| mmlu-pro | 50 | 5 | 9 | 9 | 16 | 15 |
| mmlu-prox-de | 50 | 4 | 11 | 11 | 7 | 6 |
| supergpqa | 50 | 4 | 9 | 9 | 7 | 7 |
| overall | 350 | 99 | 100 | 100 | 128 | 129 |

For continuation scoring, the default hybrid changed one answer relative to Qwen. It gained 0 correct answers and lost 0. The exact two-sided McNemar p-value was 1. The centered diagnostic obtained 95/350. The default hybrid with a shuffled quantum question obtained 100/350.

For letter scoring, the default hybrid changed 10 answers relative to Qwen. It gained 4 correct answers and lost 3. The exact two-sided McNemar p-value was 1. The centered diagnostic obtained 130/350. The default hybrid with a shuffled quantum question obtained 129/350.

These small, heterogeneous samples do not demonstrate quantum advantage. Similar aggregate scores do not establish that the models are equivalent. Strong agreement is expected because the default correction is bounded and Qwen remains the primary scorer. Generation also depends on Qwen. On the sky prompt, Qwen and the Aer-scored hybrid both selected proposal zero from three candidates.

## Standalone export

Use the existing LRZ checkout and the same environment as FastEval. Run from
the repository root on `main`. The check requires a complete V8.8 setup,
the matching V8.7 quantum checkpoint, cached Qwen files and both 350-item
reports. Set `V880_RUN` if they live outside `results/v880-qwen`. Allow
about 1.8 GB of extra disk space per export.

```bash
export PY=.venv-qcenn/bin/python
bash scripts/v880.sh check
```

To require a particular source checkpoint, append `--expect-sha` followed
by the SHA-256 printed at setup. The check runs both audits, refreshes the
summary CSVs, exports the two models and tokenizers, and runs an offline
generation test. It prints `LOCAL_TEST_PASSED` with the bundle directory and
a separate publish command. Keep the directory for local use or transfer it
intact. For example, set `BUNDLE` to that printed path and run

```bash
"$PY" "$BUNDLE/run.py" "Why is the sky blue?"
"$PY" "$BUNDLE/run.py" --aer "Why is the sky blue?"
```

To release publicly, authenticate with `.venv-qcenn/bin/hf auth login`, check
the account using `.venv-qcenn/bin/hf auth whoami`, then run the printed
`bash scripts/v880.sh publish "$BUNDLE"` command with the actual directory.
The publisher verifies the local file hashes, fetches the pinned Qwen license
and uploads the inference files and aggregate scores directly from LRZ to
the signed-in account's public QCeNN-V8.8 model repository. It refuses to
overwrite an existing model. Raw task records, logs, local setup paths and
the private test receipt stay on LRZ. The public model uses a custom Python
runner. QCeNN-QML attribution and noncommercial licensing terms apply, and
third-party files retain their own licenses.
