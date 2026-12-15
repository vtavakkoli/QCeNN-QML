# QCeNN-Laya V0.8

V0.8 tests whether structured inputs improve teacher imitation, and whether parity contributes after matching the predictor. It builds on the [visibility study](LAYA_VISIBILITY.md) and leaves the previous launchers and checkpoints intact. This is hybrid distillation with a learned classical angle map, exact differentiable simulation, and CPU Aer MPS readout.

## LRZ quick start

From the repository root in an exclusive Linux allocation with 320 CPU slots and eight visible GPUs, use the existing .venv-qcenn environment. The wrapper launches one coordinator. It does not request scheduler resources.

```bash
git fetch origin
git switch codex/laya-visibility-lrz
git pull --ff-only origin codex/laya-visibility-lrz
.venv-qcenn/bin/python -m pytest -q tests/test_laya_v080.py
RUN=results/laya-v080-$(date +%Y%m%d-%H%M%S)
export RUN
mkdir -p logs
nohup bash experiments/run_laya_v080_lrz.sh > "logs/$(basename "$RUN").console" 2>&1 &
echo "PID $!    Results $RUN"
tail -f "logs/$(basename "$RUN").console"
```

The wrapper uses results/qcenn-laya-v050-full/data when its manifest exists. To use another completed teacher cache, export LAYA_DATA with the absolute path to the data directory before launching. If no default cache exists, the existing v0.50 preparation generates one under the new run using the pinned teacher and one device. The wrapper refuses to overwrite a run. Set PYTHON_BIN to override the Python executable.

The original teacher cache holds hashes and targets. V0.8 reloads the matching dataset revision through datasets, joins raw records on workflow, case and question, and compares recomputed lexical vectors with cached vectors. The dataset must be accessible locally through the Hugging Face cache or over the network during preparation. A join, revision or input mismatch stops the study. Only state and question text are encoded, with workflow selecting the invoice extractor. The encoder never receives the target, factors, label agreement or case identifier. Invoice identifiers inside the state are used to detect repeated bills.

### Optional semantic control

Append `--minilm` to the wrapper command for a separately scored classical control. It needs transformers, huggingface_hub and safetensors, and access to the pinned sentence-transformers/all-MiniLM-L6-v2 snapshot. It uses frozen PyTorch weights, 256-token chunks covering the entire serialized input, masked mean pooling, unit normalization and ridge regression on log targets. The embedding never enters the circuit models. Feature preparation runs once on the first allocated GPU or CPU. Its duration and model revision are in freeze.json. Keep the existing CUDA build of PyTorch.

### Separate training and testing

Use a fresh root for this alternative. Omit --data to prepare a new teacher cache.

```bash
PY=.venv-qcenn/bin/python
RUN=results/laya-v080-staged-$(date +%Y%m%d-%H%M%S)
"$PY" -u experiments/launch_laya_v080.py train --root "$RUN" \
  --data results/qcenn-laya-v050-full/data --cpus 320 --gpus 8 --aer-workers 80 \
  --sizes 1024 2048 4096 --widths 8 12 16 20 24 28 32 --seeds 41 42 43 44 45 \
  --teacher-weight 1 --steps 256 --shots 4096 &&
"$PY" -u experiments/launch_laya_v080.py test --root "$RUN" --cpus 320 --gpus 8 --aer-workers 80
```

The full run uses 240 training and 60 validation cases per workflow per seed. The 400 official test cases yield 2,000 decisions per seed. The five repetitions reuse these cases, which also overlap earlier studies. They do not provide five independent test sets. Freeze all choices before evaluating any new confirmation cohort.

Up to 32 CPU encoding workers prepare the input matrices. One process per GPU handles independent schema and seed jobs in the training and exact testing phases. The 80 CPU Aer workers then receive four slots each. These are resource budgets. No speedup is assumed. The timeout defaults to 28,800 seconds per worker stage.

## Experiments

| Report key | Input and model |
| --- | --- |
| cached | Original cache features with a freshly fitted normalized-angle ridge model |
| wide | Largest requested lexical hash dimension with the same model |
| paths | Wide hash plus 1,024 signed JSON path and speaker features |
| question | Paths plus 512 question, criterion and token interaction features |
| full_1024, full_2048, full_4096 | The indicated lexical dimension plus all three structured blocks, including 256 numeric features |
| selected_linear | Lowest validation KL among the full feature configurations |
| nonlinear_parity | Selected input and width with a 64-unit tanh residual angle predictor |
| nonlinear_no_parity | Matched predictor, independently refitted with unit visibility |
| nonlinear_logistic | Matched residual predictor with a logistic tree link |
| minilm_classical | Optional frozen semantic control |
| prior | Training target mean |

The numerical block includes signed magnitudes and logarithmic bins. The invoice extractor compares quantities billed, ordered and delivered, compares USD totals and prices, checks line arithmetic and detects repeated invoices. It avoids monetary comparisons for non-USD invoices. Thread features retain roles and the last speaker.

Each linear configuration independently selects width and penalty (0.01, 0.1 or 1) by validation KL. Weighted ridge uses a shared input Gram matrix and per-node Cholesky solves. The three residual models use the same features, parameter counts and update budget. Their initializations account for each link. Each can retain its initialization or choose a validation checkpoint every eight Adam steps and at the final step. A recorded step of zero means refinement did not improve validation KL. Parameter counts and steps are recorded per schema. The neural angle map runs classically at inference. The baseline comparisons do not establish computational quantum advantage.

## Interpreting a completed run

The report includes exact metrics per seed and paired KL differences against controls. Negative parity-minus-control values favor the parity model. The intervals resample complete cases within workflow, without multiple-comparison correction. Only nonlinear_parity is measured. In measured results, original_counts refers to the full implementation of that model, not to an older checkpoint. The compact circuit computes parity visibility on the host. Adaptive counts replay prefixes of full measured streams. Any shot savings are estimates. The default experiment executes 20,000 circuits and requests 81,920,000 total shots.

For every seed the lower agreement confidence endpoint must reach 0.80, teacher TV must be at most 0.10 and teacher TV must beat the prior. The gates in report.json show exactly which conditions passed. QUALITY_FAILED and SIMULATION_CHECK_FAILED exit 2. A synthetic run can only return SMOKE_ONLY on success.

Keep freeze.json, freeze.sha256, features/, models/ and the original data path for reproducibility. The test command verifies the model and feature hashes, dataset provenance, splits, software versions and source files. To retry an interrupted test, copy the freeze files and both model and feature directories into a fresh root first. The compact analysis.zip includes scores, case mappings, predictions, raw counts and test arrays. It excludes training features, models and the teacher cache. Check receipt.json for CRC verification and SHA-256.

## CPU checks

```bash
.venv-qcenn/bin/python experiments/launch_laya_v080.py all --root results/laya-v080-smoke \
  --synthetic --gpus 0 --cpus 4 --aer-workers 2 --steps 8 --seeds 41 --shots 256
.venv-qcenn/bin/python experiments/pilot_laya_v080.py --root results/laya-v080-dev
```

The second command is a separate development diagnostic using only the public training split of [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/fab1839aa329dab5429c3084a62b3e96ba2b3113). It requires PyArrow and huggingface_hub. The pilot uses 192 fit, 48 validation and 60 held-out cases per workflow, permutation seed 411, model seed 41, four widths (8, 16, 24, 32) and 64 steps. It uses benchmark soft targets and scores exact predictions against benchmark hard labels. It does not run Laya, Aer or the official test split. The cached column here reconstructs the 256-dimensional lexical features.

| Workflow | Lexical ridge | Structured linear | Nonlinear parity | Nonlinear without parity |
| --- | ---: | ---: | ---: | ---: |
| Agent trace observability | 78.33% | 83.67% | 81.00% | 82.33% |
| Customer service | 59.67% | 68.67% | 68.67% | 68.00% |
| Invoice processing | 64.00% | 78.33% | 78.33% | 78.33% |
| Security incidents | 71.00% | 71.67% | 71.67% | 72.00% |
| Overall | 68.25% | 75.58% | 74.92% | 75.17% |

The [development scores](LAYA_V080_PILOT.csv) include TV against benchmark distributions. These descriptive results do not measure teacher fidelity. They favor testing the input encoding and give no evidence of a parity accuracy gain.

The local CPU checks used PyTorch 2.15.0+cpu, NumPy 2.3.5, SciPy 1.17.0, Qiskit 2.6.1 and Aer 0.18.2. The optional encoder was exercised with transformers 4.57.6. Full LRZ execution requires a CUDA-enabled environment.

[License](../LICENSE) · [Citation requirements](../NOTICE.md)
