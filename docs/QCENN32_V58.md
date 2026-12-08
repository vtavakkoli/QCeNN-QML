# V5.8 — fixed-budget variance-allocated overlaps

## Experimental motivation

The supplied V5.7 ten-case report shows that the five isolated families
pass their diagnostic gates (hidden relative RMSE 0.04521, 0.03884,
0.03008, 0.02761 and 0.01961). None is a full-scope pass. The best
full-scope run, F57-U-bound, achieved 0.06184 hidden RMSE, 0.03189
relative logit RMSE and +0.00518 teacher NLL at 70.894 billion shots.
The other full-scope runs were worse in hidden RMSE despite larger
shot budgets. Do not select a winning policy from one token prediction
without replication. V5.7 reports were generated from a dirty working
tree and have a package-metadata mismatch; preserve the source hashes
and repeat the control from a clean checkout.

The seven real integer tiles tested in J57 give aggregate relative RMSE
0.008278 for 5-bit two-limb encoding and encoded readout error at
floating-point rounding scale. This motivates future matrix-scale
integer MAC tests; V5.8 does not substitute these probes for full measured
overlaps or claim a full integer model.

## Method

Each dense dot has B blocks, a fixed average shot budget S, and
independent norm-product weights w_j = ||a_j||_2 ||b_j||_2.
For signed overlap sampling, w_j^2 / N_j bounds readout variance.
Minimize sum_j w_j^2/N_j subject to sum_j N_j = B*S, with a positive
floor (default S/4), quantum-sized buckets (default 16384, reduced to
the gcd with S), and deterministic integer rounding. If rounding raises
the bound relative to uniform, use uniform allocation. The policy
uses only the separately encoded operand norms, not native dot
products, measured output targets or teacher labels. All selected
blocks are still executed and measured. The host aggregates measured
readouts and controls scheduling. The proxy bound improvement does
not prove a model-level accuracy improvement.

For identical blocks, norm allocation conserves the total circuits
and shots exactly per dot. Partition selection, when enabled, is
inherited from V5.7. We compare the allocation proxy with uniform shots
on the same selected blocks. Work is grouped by shot count using
bounded dot groups and the existing process pool, SQLite replay and
audit; per-operator and global counts must equal the plan. The runner
also reports the maximum sampled-prefix hidden RMSE versus the teacher
in addition to the existing expectation-relative gate.

## Experiments

| Case | Allocation | Partition | Purpose |
| --- | --- | --- | --- |
| A58-F-control | uniform | min-bound | reproduce F57 |
| B58-norm-bound | all blocked dense | min-bound | matched-shot allocation |
| C58-norm-contiguous | all blocked dense | contiguous | separate partition effect |
| D58-norm-targets | selected output/down/adapter kinds | min-bound | targeted allocation |
| E58-front-precision | all blocked dense | min-bound | double front projection shots, raise small adapter and recurrent overlaps |
| F58-state-precision | all blocked dense | min-bound | raise base/critical shots to 131072, moment shots to 524288 |
| G58-combined | all blocked dense | min-bound | double front and state precision, raise small overlaps |

A–D use the F57 circuit counts and nominal 70.894B shot budget.
Based on the supplied plan, E/F/G should require approximately
87.283B/90.344B/93.818B shots respectively; actual plan checks are
authoritative. Allocation applies only when an operator has multiple
blocks. All seven cases sample every routed arithmetic family in the
first decoder layer. No thresholds are relaxed; partial-layer or
one-window passes cannot establish full-model generalization.

## Run on QLM2

Use the repository root and the actual environment Python. Do not
change sources while another replayable experiment is running.

    git switch main
    git pull --ff-only origin main
    export PY="$PWD/.venv-qcenn/bin/python"
    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pytest -v tests/test_qcenn32_v58.py tests/test_qcenn32_v57.py

If GPUs 0,1,2,3,4,6,7 and 224 logical CPUs are free and authorized:

    mkdir -p logs
    nohup "$PY" -u experiments/launch_qcenn32_v58.py --root results/qcenn32-v58-prefix1 --gpus 0,1,2,3,4,6,7 --cpus 224 --threads-per-gpu 32 --shot-cap 100000000000 > logs/qcenn32-v58-prefix1.log 2>&1 &

Use a fresh root for every run. Restrict CPU affinity to your available
allocation, or use --cpu-offset where appropriate. The launcher checks
GPU occupancy and plans each case before executing it.

    "$PY" experiments/launch_qcenn32_v58.py --root results/qcenn32-v58-prefix1 --report-only

Repeat promising cases with a fresh seed and a fresh root before
expansion. The unchanged mandatory prefix and output gates must pass.
Use --prefix-layers 2 --prior-root results/qcenn32-v58-prefix1
--cases <successful-case> and plan again; deeper stages will likely
require larger authorized budgets. There is no automatic threshold
relaxation or silent fallback. The full held-out stage still requires
the full diagnostic predecessor and at least 100 predictions.
