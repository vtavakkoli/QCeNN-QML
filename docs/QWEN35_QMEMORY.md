# QCeNN-24-QMemory (V3)

Persistent heralded quantum memory extension of QFull V2. This changes
the memory representation and recurrence; it does not claim that the
entire model is a single coherent quantum computation. Embeddings, frozen
pretrained weights, classical training, coefficient encoding and host
communication/readout remain. V3 starts from exact V2 checkpoint SHA256
1286d8f48c6966b84bf01981c0a3e77cf43293f2620db7a27f637bc23022e75f.

## Exact affine recurrence and quantum register

For each value column, with key k, value v, beta in [0,1] and a=exp(g),
the update is s' = a (I - beta k k^T) s + beta k v.
The output is q^T s'. Store the augmented amplitude [s/C; 1] with
a fixed reference/anchor in a separate branch, initialized once at
|anchor,0>. C>0 is a scale affecting readout variance, not the map.

Let e=k/||k||, gamma=beta||k||^2. Rotate the key direction into row
zero on the data branch. On the two-dimensional span of |data,0>
and |anchor,0>, apply the block

    M = [[a(1-gamma), beta ||k|| v/C],
         [0,          1              ]].

On other data rows the map is a I. Use M=U diag(sigma) V^T, and
alpha=max(1,a,||M||_2). Apply V^T controlled on row zero, then a
herald RY whose accepted amplitude is sigma/alpha for those two
coordinates and a/alpha on other data rows, followed by U and the
inverse key-basis change. Padded anchor rows cannot enter the
occupied subspace. This realizes the desired affine block divided
by alpha on herald zero. SVD is only 2x2 and uses current input
coefficients, not the state. Signed input loading uses explicit
uniformly controlled RY trees; no previous state is loaded.

After T successful updates the unnormalized anchor amplitude is
1/prod(alpha_t), with p_ref its square. No classical recurrent
state update, intermediate memory measurement or memory reset
occurs in this circuit. The **deferred** variant uses one fresh
herald qubit per step; **reset** variant measures and resets only
the herald qubit, discarding trajectories with any failure.
The latter requires dynamic-circuit support on hardware.

To read q^T s at a prefix, rotate normalized q into data row zero
and interfere the data and reference branches with H. With joint
successful-herald probabilities p+ and p- for row zero,

    y = C ||q|| (p+ - p-) / (2 p_ref).

The decoder uses the known normalizer p_ref from gate coefficients,
not the classical state, for unbiased ideal-gate estimation. A separate
Z-basis run measures the anchor probability to audit that normalizer.
Raw counts, acceptance, predicted and observed reference shots,
standard error, depth and CX costs are saved. Low reference count
budgets fail explicitly. Postselection probability can become very
small with long sequences; C trades signal strength against acceptance.

For a 128-dimensional key this needs 8 retained memory qubits per
value column and 1 herald per step (or a reused herald in reset mode).
Each selected head/column/prefix requires 2 measured circuits, with
prefix replay. For T outputs total update steps per selected column
across the two readout bases are T(T+1). The state is persistent
within each circuit, not between independent executions or across
autoregressive model calls. No-cloning/readout costs cannot be ignored.
All unselected coordinates/operators remain classical expectations.
Optional V2 operator scopes can be measured in the same model forward
pass. Even when all scopes are selected, host encoding, intermediate
cross-operator readout and aggregation remain. A fully coherent LLM
would require quantum interfaces between all layers, nonlinear
reversible computation and a coherent token-generation protocol.

## Actual model smoke test and V3 training

Use only allocated GPUs/CPUs. Qiskit tests are required before
measured results are claimed.

    export PYTHONPATH="$PWD/src:$PYTHONPATH"
    .venv-qcenn/bin/python -m pytest -q tests/test_qwen35_qmemory.py
    .venv-qcenn/bin/python -u scripts/run_qwen35_qfull.py train \
      --persistent-memory --start-from v2 --steps 2 \
      --run-dir results/qcenn24-qmemory-smoke --seq-len 8 \
      --chat-seq-len 128 --train-windows 8 --val-windows 2 \
      --chat-train-windows 8 --chat-val-windows 2 \
      --noise-val-windows 1 --noise-every 2 --eval-every 2 --threads 8

    RUN="$PWD/results/qcenn24-qmemory-v3"
    .venv-qcenn/bin/python -u scripts/run_qwen35_qfull.py train \
      --persistent-memory --start-from v2 --steps 600 --run-dir "$RUN" \
      --seq-len 64 --chat-seq-len 192 --train-windows 2048 \
      --chat-train-windows 512 --val-windows 16 --chat-val-windows 16 \
      --chat-revision bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a \
      --lr 0.00005 --lr-end 0.000005 --kl-weight 2 --eos-weight 0.25 \
      --shots 1048576 --noise-every 8 --threads 32

    .venv-qcenn/bin/python -u scripts/run_qwen35_qfull.py evaluate \
      --persistent-memory --run-dir "$RUN" --match-v1 --wiki-windows 64 \
      --wiki-seq-len 128 --noise-seeds 3 --limit 100 --generate 256 --threads 32

V3 uses differentiable classical exact affine expectations, not quantum
training. It intentionally replaces V2's quantized/clipped interval decay
with exact exp(g) per update; compare the fixed-weight initial conversion
and final same-weight V2-recurrence ablation. The inherited noise surrogate
applies to non-memory operators only; actual memory shot robustness is
measured separately, not silently approximated by V2's innovation noise.
V3 has a single joint stage, not nine cumulative stages. Stage zero may
be selected by the validation gate. Evaluation includes native, V1,
V2, V3 initial, final and memory-disabled (same final weights) on
identical WikiText offsets, with paired bootstrap and matched benchmark
manifests. GPQA/IFEval availability is reported rather than fabricated.

## Actual measured persistent memory (before or after training)

Small diagnostic on real V2 tensors, converted to V3 recurrence:

    .venv-qcenn/bin/python -u scripts/run_qwen35_qmemory.py measure \
      --run-dir results/qcenn24-qmemory-v3 --candidate v2 \
      --memory-layers 0 --memory-heads 0 --memory-columns 0,1,2,3 \
      --token-ids 264,3177,198 --shots 65536 --plan-only

Remove --plan-only and use --measure-name memory-v2-conversion
--max-circuits 24 to run exactly 24 circuits. This is not a result on
trained V3 unless checkpoint identity and architecture match.

After full V3 training, use --candidate final (default) and
--measure-name memory-v3-final. Scale coverage using multiple heads
and columns, layers, context lengths, and shots. Use --flag-mode reset
for the dynamic herald experiment; do not confuse it with resetting
the retained memory. Default deferred mode has no intermediate
measurements anywhere in the memory circuit. Use --plan-only before
raising budget. To combine with V2 circuit families, add e.g.
--operator-families rope --operator-layers 3 --operator-kinds rope-key;
the resource planner accounts for both. 'all' scopes are available but
must be budgeted explicitly. Only those selected operators and memory
coordinates are measured; no target fallback. Actual measured outputs
are injected into the remaining model, not just compared externally.

Raw count archive: RUN/MEASURE_NAME/research-results.zip.
Compact summary archive: RUN/research-results.zip.

## Standalone V3 research artifact

    .venv-qcenn/bin/python -u scripts/run_qwen35_qfull.py export \
      --persistent-memory --run-dir "$RUN" --threads 16
    .venv-qcenn/bin/python -u scripts/run_qwen35_qfull.py upload \
      --persistent-memory --run-dir "$RUN"

Offline inference loads the V3 backend automatically from checkpoint
metadata. Use the actual-model memory runner with --bundle . and
explicit token IDs to measure from local weights. Standard upload gates
still require a completed measured report, finished evaluation and
passing validation quality gate; research overrides must be explicit.
No new full-model results or physical quantum hardware tests are
claimed until the experiments have run.
