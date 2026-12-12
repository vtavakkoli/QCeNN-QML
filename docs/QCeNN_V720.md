# V7.2 staged hybrid experiment

This is a distinct research track alongside the V7.1 quantum sequence core. V7.2 retains native causal attention, layer norms, embedding, output head, skip connections and every feed-forward module except one. It replaces that **entire MLP branch** with a token-local 24-wire quantum feature map and two fitted classical projections. The rest of the language model provides most of the language capacity. No additional teacher is called at generation time.

## Run on an allocated eight-A30 node

Use the repository root with PyTorch, Transformers (4.56 or newer), Qiskit, Aer, huggingface_hub and pyarrow available in the chosen environment. Check the allocation and available device memory first. The default experiment downloads Qwen3-4B-Instruct-2507, Dolly 15k, and the same seven benchmark sources as V7.1. The 4B model needs approximately 8 GB per worker for bfloat16 weights alone. Use a new output directory. Reserve space for the model, datasets and per-layer checkpoints.

```bash
export PYTHONPATH=src:scripts
export PY=.venv-qcenn/bin/python
export ROOT=results/v720-qwen
mkdir -p logs
nohup "$PY" -u scripts/study_qcenn_v720.py --root "$ROOT" --base qwen --threads 16 > logs/v720.log 2>&1 &
tail -f logs/v720.log
```

Per-layer progress is in `$ROOT/fit-*.log`. The launcher starts one independent fit on each of eight visible GPUs (layers 8, 12, 16, 18, 20, 23, 26, 30, zero-based). With `--base smol` it uses SmolLM2-135M-Instruct and indices 6, 9, 12, 15, 16, 19, 22, 25. Each worker uses up to 16 PyTorch CPU threads by default. Per-worker capture retains at most 65,536 input/output pairs in host RAM. The combined cache payload for eight Qwen workers is about 5 GiB at bfloat16 plus overhead. Device memory is separate for each worker. The study spends compute on eight distinct candidates and matched controls. Filling all available RAM would add no observations.

The supervisor rejects a partial set of fits. Each candidate uses a shared shuffled split of 1,024 training and 64 validation questions from [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0). Use `--chat-file` for alternative instruction/response JSONL. Fitting takes up to 96 evenly spaced positions per sequence until the token budget is reached. The selection rule requires all of the following.

- Validation response NLL increases by at most 0.1 nats per target over native.
- Mean KL from native is at most 0.15 and below the deleted-MLP control.
- Three development prompts produce distinct replies passing a basic repetition and length check. This checks form only. Inspect the saved responses for factual errors.

Among eligible candidates the smallest validation KL wins. These are engineering thresholds. If all fail the study stops with diagnostic reports. A single chosen checkpoint then runs seven paired FastEval-50 tasks on devices 0–6 and free generation on device 7. Check `summary.json`, `selection.json`, and `generation.log`. The seven tasks compare native, deletion, matched classical and quantum variants with the same questions and mean answer log likelihood, using full prefixes and cached prefill. The measured mode is a separate generation audit. Use `--eval-only` with the same root to retry evaluation after selection. Running again replaces the evaluation logs and reports.

```bash
LAYER=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["layer"])' "$ROOT/selection.json")
RUN="$ROOT/layer-$LAYER"
"$PY" scripts/run_qcenn_v720.py generate --run "$RUN" --device cuda:0 --new-tokens 128
"$PY" scripts/run_qcenn_v720.py generate --run "$RUN" --device cuda:0 --control native --new-tokens 128
"$PY" scripts/run_qcenn_v720.py generate --run "$RUN" --device cuda:0 --engine aer --shots 4096 --threads 16 --new-tokens 64
```

## Model and controls

The first projection uses ridge-regularized reduced-rank regression on the original MLP inputs and outputs. A randomized low-rank SVD of the whitened cross-covariance supplies 24 directions. Each token's angles pass through arctangent. Four six-wire cells use RY and CZ layers, with an inter-cell CZ ring and terminal parity readout inherited from V7.0. Two additional rotation layers use fixed seeded angles. A second ridge regression maps 252 expectations back to the residual update. This is classical fitting with simulated quantum features. The matched classical control uses the same directions, independent sine features and their within-cell products, and a separately fitted readout. The skip control returns zeros for the MLP residual.

Aer measures one circuit per processed token including the prompt, then one per incremental decode step. The much faster ideal path evaluates factored observables. The latter is classically efficient. Neither the circuit construction nor benchmark performance establishes a quantum advantage.

## Small single-layer run

```bash
"$PY" scripts/run_qcenn_v720.py fit --run results/v720-small --base smol \
  --layer 16 --examples 96 --validation 16 --tokens 6144 --context 192 --max-answer 24 \
  --chat-file "$CHAT_FILE"
"$PY" scripts/fast_eval_qcenn_v720.py --run results/v720-small --task piqa
```

For the small run, set CHAT_FILE to the local JSONL path. A local checkpoint provided through `--local-model` must remain available at that path. Use the pinned remote model name for portable runs.

## Background

- [MOHAWK](https://arxiv.org/abs/2408.10189) studies staged architecture distillation.
- [ShortGPT](https://arxiv.org/abs/2403.03853) motivates the layer removal control.
- [From Layers to Submodules](https://arxiv.org/abs/2606.02559) investigates finer-grained replacement.
- [Multi-head Quantum Neural Networks](https://arxiv.org/abs/2611.15250) motivates comparisons to matched classical components.

## CPU pilot results

The small run used pinned SmolLM2 weights and Dolly data, seed 720, with 6,144 captured positions. Layer 16 was the sole candidate meeting the KL and NLL thresholds across layers 16, 20 and 24. The 16 validation questions contained 303 response targets. Native NLL was 2.519 and hybrid NLL was 2.553. The three generation checks were collected on the chosen layer after screening. The supplied V7.1 chat log covers a different set and cannot be compared directly to those NLLs.

| Model | Matched FastEval correct out of 350 |
| --- | ---: |
| Native SmolLM2 | 96 |
| V7.2 hybrid | 96 |
| Matched classical replacement | 95 |
| Deletion | 89 |
| V7.1 definitions checkpoint | 77 |

The hybrid gained 12 and lost 12 questions relative to native, and gained four and lost three relative to the classical replacement. The 24-wire Aer run on the quantum computing prompt used 100 calls at 4,096 shots each, with transpiled depth 93 on the first call. Its answer contained repetition and misleading analogies. This pilot supports further study of fidelity. The larger Qwen configuration and eight-GPU orchestration still require LRZ verification.
