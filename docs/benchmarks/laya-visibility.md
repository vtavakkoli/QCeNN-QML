# Laya visibility study on LRZ

Use one Linux node with an exclusive allocation of 320 CPU slots and eight visible GPUs. Run from the repository root. The [v0.6.0 pilot](../QCeNN_LAYA_V060.md) is unchanged. This experiment uses hybrid training, classical lexical features, input-dependent angle binding, differentiable exact simulation and terminal CPU Aer measurements. It provides no QPU results or speedup claims.

## Run

Use the existing Laya environment with CUDA-enabled PyTorch, NumPy, SciPy, threadpoolctl, Qiskit and Aer. The CPU fixture was tested with PyTorch 2.15.0+cpu, NumPy 2.3.5, SciPy 1.17.0, Qiskit 2.6.1 and Aer 0.18.2. Keep the CUDA build on LRZ. Fresh preparation also needs the Laya SDK, datasets, huggingface_hub and access to the snapshots. A complete v0.50 cache avoids that step.

Check visibility in the same allocation that will run the experiment.

```bash
PY=.venv-qcenn/bin/python
"$PY" -c 'import os,torch,qiskit_aer,scipy,threadpoolctl; print(len(os.sched_getaffinity(0)),torch.cuda.device_count(),torch.version.cuda)'
"$PY" -m pytest -q tests/test_laya_visibility.py tests/test_laya_v060.py
```

The following command uses the full study defaults. Use a new directory for each run. Keep both commands in the same shell if using shell variables.

```bash
PY=.venv-qcenn/bin/python
RUN=results/laya-visibility-$(date +%Y%m%d-%H%M%S)
CACHE=results/qcenn-laya-v050-full/data
DATA=()
if test -f "$CACHE/manifest.json"; then DATA=(--data "$CACHE"); fi
mkdir -p logs
LOG=logs/$(basename "$RUN").log
nohup "$PY" -u experiments/launch_laya_visibility.py all --root "$RUN" \
  --gpus 8 --cpus 320 --aer-workers 80 "${DATA[@]}" \
  --seeds 41 42 43 44 45 --widths 8 12 16 20 24 28 32 \
  --steps 256 --shots 4096 --teacher-weight 1 > "$LOG" 2>&1 &
echo "$!" "$RUN" "$LOG"
tail -f "$LOG"
```

For separate stages, use a fresh RUN and the same DATA array. Training writes the content hashes, chosen checkpoints and validation results. Testing reads the original cache path and frozen settings. Keep the source, dependencies, data and models unchanged.

```bash
RUN=results/laya-staged-$(date +%Y%m%d-%H%M%S)
"$PY" -u experiments/launch_laya_visibility.py train --root "$RUN" \
  --gpus 8 --cpus 320 --aer-workers 80 "${DATA[@]}" &&
"$PY" -u experiments/launch_laya_visibility.py test --root "$RUN" \
  --gpus 8 --cpus 320 --aer-workers 80
```

An interrupted test can be retried by copying only freeze.json, freeze.sha256 and models/ to a new directory, then running test on that directory. The absolute data path in freeze.json must remain readable. The launcher refuses an existing test directory. The default timeout is 14,400 seconds per computational stage. Set --timeout for a different limit.

For an offline check, use a fresh output directory. The fixture uses synthetic targets and is always tagged SMOKE_ONLY on success.

```bash
"$PY" experiments/launch_laya_visibility.py all --synthetic --root results/laya-smoke \
  --gpus 0 --cpus 4 --aer-workers 2 --widths 8 24 --seeds 41 --steps 8 --shots 256
```

## Resource use

* Without --data the launcher calls the existing v0.50 preparation on one device, requests 65,536 bytes per input, resolves the dataset revision and pins the Laya teacher. The prepared files remain in RUN/data. With --data the input must pass the existing provenance and checksum checks and cover every workflow and all five decisions per case.
* Training and frozen exact evaluation distribute independent workflow, question schema and split-seed jobs over eight PyTorch workers. Each GPU handles a batch of circuit variants. The batched weighted ridge solve shares the factorization across variants. Small problems can leave accelerators underutilized. Each process uses the repository GPU lease and a disjoint CPU mask.
* The GPU stage ends before the CPU Aer MPS stage starts. With 320 slots, 80 workers get four slots each. These are limits. Actual utilization depends on circuit size and Aer. The launcher checks CPU affinity and CUDA visibility and acquires per-user CPU locks against other visibility launches. It does not allocate scheduler resources or override running jobs.
* With the default five splits the same 2,000 official test decisions are evaluated five times. Two circuit realizations per decision give 20,000 circuits and 81,920,000 requested shots. Count unique test cases as 400. Pilot cases may overlap. Use a fresh cohort for a prospective confirmation.

## Methods and interpretation

Each seed repartitions the 300 development cases per workflow into 240 training and 60 validation cases. Case IDs stay together. The official test cases never enter a fit. The default target is the teacher distribution. Use separate roots with --teacher-weight 0.5 for the mixed target or 0 for benchmark soft labels. Even the latter uses a teacher for evaluation. Benchmark labels are model-generated.

| Exact arm | Procedure |
| --- | --- |
| original | v0.6.0 bounded encoder and weighted ridge |
| normalized | tanh of the folded feature divided by the square root of the memory cell size, then ridge |
| direct_kl | Original encoder with validation-selected KL refinement |
| normalized_kl | Normalized encoder with fixed unit scale and KL refinement |
| learned | Normalized encoder with one trainable scale per schema and width, initialized at one and bounded between zero and two |
| no_parity | Refit the tree at unit visibility, with KL refinement |
| logistic_tree, linear_softmax, mlp, prior | Matched lexical features, logistic branch model, linear head, 64-unit tanh network and training target mean |

The three ridge penalties are 0.01, 0.1 and 1. Adam uses full batches at 0.015. Validation KL selects checkpoints every eight steps and at the final step. Refined arms can retain their initial ridge fit. Each family's selected width minimizes validation KL per schema. The reported KL floor uses the teacher distribution projected onto each input's reachable branch intervals. Logs clamp probabilities at 1e-14. Negative learned-minus-control KL favors the learned arm. Intervals use 2,000 case bootstrap draws stratified by workflow within each seed. They are descriptive and unadjusted for multiple comparisons.

Only the validation-selected learned arm gets two independent Aer executions. The original implementation retains parity cells. The compact control computes visibility on the host and uses a prefix rotation of arccos(v cos(theta)) per legal split. It reproduces ideal answer probabilities and does not preserve the joint memory state. Reported gate counts and depths are logical, before device mapping.

Both circuits run the full shot cap. The adaptive diagnostic replays prefixes of each ordered Aer stream. At 64 shots and each doubling below the cap it compares the leading two counts with a one-sided binomial test at 0.05 divided by the number of looks and K−1 competitors. Otherwise it takes the full-cap decision. Ties abstain. The reduction is a counterfactual shot budget. The replay itself saves no simulator time. Decisions forced at the cap have no early-stopping guarantee.

## Outputs

* report.json contains exact results for all arms, paired KL intervals, measured workflow scores, shot budgets, resources and timings. predictions.json retains raw counts, adaptive prefix counts and circuit costs. test/ stores per-item probabilities, floors, angles, cases and labels.
* freeze.json records seeds, source hashes, training options, cache provenance, split IDs and checkpoint hashes. Keep models/ and the data cache for replay.
* analysis.zip collects reports, predictions, the manifest and test arrays. receipt.json records the ZIP SHA-256 and CRC check. The compact export omits the model and data directories.
* QUALITY_PASS requires the original implementation to meet all three pilot quality conditions on every seed. The lower 95% case-bootstrap agreement endpoint must reach 0.80, teacher TV must be at most 0.10 and teacher TV must beat the prior. QUALITY_FAILED and SIMULATION_CHECK_FAILED exit 2. A missing report or receipt means the run is incomplete.

## Reproduce the separate FastEval archive study

```bash
"$PY" experiments/audit_laya_fast50.py qcenn-laya-fasteval-48619788400.zip \
  --root results/laya-fast50-audit --repeats 2000
```

The input ZIP must contain report.json and predictions.json at its root. This CPU-only reanalysis checks the stored prediction hash and uses the frozen 300-question, 1,024-shot record. The six CSVs describe point predictions, paired tests, output-only state preparation and multinomial resampling. The resampling quantiles cover shot variation conditional on this cohort. No teacher calls or training occur.

[Repository license](../../LICENSE) · [Citation requirements](../../NOTICE.md)
