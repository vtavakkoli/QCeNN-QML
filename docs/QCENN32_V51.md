# V5.1 — signal-normalized query-dual readout

V5 validated full-head amplitude memory in exact simulation. Its direct
anchor-interference readout failed on tiny signals at 65,536 shots.

V5.1 introduces an alternative hybrid algorithm, not a direct measurement
of the V5 persistent quantum state. For zero initial memory, propagate the
query backwards through the known input-dependent affine linear maps.
The resulting coefficients c_j depend on q, k, decay and beta, not values.
Then q^T S_T = sum_j c_j v_j^T. A signed quantum overlap estimates each
selected column, normalizing the coefficient and value history vectors
independently. The measurement scale is their norm product, and no
postselection is needed. Cancellation can still make relative errors large.

The classical host performs query propagation and state preparation.
This is a hybrid history readout; it does not eliminate classical
arithmetic or demonstrate a persistent fully coherent language model.
The original V5 head-memory circuit remains unchanged. The V5.1 state
comparison uses an independent matrix reference for diagnostics only.
Selected sampled outputs are never replaced with an exact answer.

For a three-token prefix, the overlap uses 3 qubits; at 128 tokens it
uses 8. Input state preparation scales with history length. Each selected
column requires a circuit and samples; there is no free all-column readout.

## LRZ matched V5 comparison

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pytest -q tests/test_qcenn32_v51.py tests/test_qcenn32.py
    "$PY" -u scripts/run_qcenn32_v51.py \
      --v3-dir ../QCeNN-QML/results/qcenn24-qmemory-v3 \
      --device cuda --sim-device CPU --threads 16 \
      --layers 0 --heads 0 --columns 0,1,2,3 \
      --token-ids 264,3177,198 --shots 65536 --exact-check --inject \
      --output-dir results/qcenn32-v51-matched

Use --columns all --prefixes all to measure/inject all 128 columns at
every token for a selected head. This needs 384 sampled circuits for
three tokens; --exact-check doubles the number of circuit executions.
Set explicit max-circuits and max-total-shots to bound resources.
The quality gate requires relative RMSE <=0.1 (absolute threshold if
near-zero signal), and optional injection checks logit RMSE and top-1.
No full-model release, quantum hardware or speedup claim is made.

Main CI now installs CPU Torch and the teacher extra before collecting
all tests. No tests are skipped to hide the original missing dependency.
