# V5 — QCeNN-32

V4.3 remains the full-width fixed-scale classical numerical reference.
V5 is a bounded **quantum circuit research prototype**, not a fully
converted quantum LLM. Every circuit has a hard ceiling of 32 logical
qubits. An independent simulator budget defaults to 20 qubits.

## Joint affine head memory

For a single 128 x 128 recurrent head, encode the vectorized state S/C
and one anchor in 14+1 qubits. The update is

    S' = decay * (I - beta*k*k^T) * S + beta*k*v^T

The gate coefficients depend on k,v,decay,beta and the static scale C,
not on the state S. Prepare the key and value directions, perform a
2x2 SVD dilation on their joint direction and the anchor, and apply
hierarchical controlled rotations to the other singular subspaces.
Uncompute the direction preparations. Each update adds a fresh herald
in deferred mode; 17 tokens fit in 32 qubits. The optional herald-reset
mode uses 16 qubits but needs mid-circuit measurement/reset and tracks
all success bits. Postselection may become prohibitive at long prefixes.

One head contains all value columns, unlike V3's independent per-column
memory. Different heads/layers are separate experiments, NOT all resident
coherent in 32 qubits. Reading all statevector amplitudes is simulation
only. A physical scalar readout uses query alignment and anchor
interference with a selected value coordinate; shot cost is reported.

## Other operators

* Controlled embedding preparation uses actual 1024-dimensional signed
  rows, a selected power-of-two address bank (default four tokens), and
  preserves coherent local addresses. Not a complete vocabulary QRAM.
* Full-input-width signed overlap circuits test selected projection and
  LM-head rows with actual model inputs. No full-vocabulary projection
  or coherent feedback loop is claimed.
* Optional selected-head injection replaces all values in that head
  with simulator-derived amplitudes in the actual 24-layer V3 forward.
  Other heads/layers and surrounding operations are classical. There is
  no fallback for selected injected heads if a circuit fails.

## LRZ

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pytest -q tests/test_qcenn32.py

    "$PY" -u scripts/run_qcenn32_v5.py --engine simulate \
      --v3-dir ../QCeNN-QML/results/qcenn24-qmemory-v3 \
      --device cuda --sim-device CPU --threads 16 --max-qubits 32 \
      --sim-max-qubits 20 --layers 0 --heads 0 \
      --token-ids 264,3177,198 --inject-memory \
      --output-dir results/qcenn32-v5-first

The report includes circuit widths, compiled CX/depth, simulation
times, statevector parity, optional raw counts and short-prompt
model diagnostics. Add --shots 65536 for sampled scalar readouts in a
fresh directory. For longer prefixes use --engine plan, or
--flag-mode reset --shots ... (no injection). No QPU evidence or
quantum speedup is implied. Accurate nonlinear coherent arithmetic,
full-vocabulary embedding/head, global memory scheduling, and token
selection are open research tasks.
