# QCeNN-24-QCoherent V4 — first coherent autoregressive prototype

V4 is a new research direction, not a released 0.8B checkpoint. V1–V3 use
classical activation communication between narrow quantum circuits.
V4 replaces this boundary with explicit signed fixed-point basis registers.
The implemented circuit is a **small coherent autoregressive hybrid decoder**:
two input tokens, width 2 or 4, two to four layers, one head, restricted
vocabulary and one to three generated tokens. Both DeltaNet and full-attention
layers execute inside a single unitary program. This does not claim that the
full V3 checkpoint can be converted or efficiently executed today.

## Quantum interface and recurrent state

1. Classical initial embedding lookup, followed by X-gate encoding.
2. Reversible scalar arithmetic on register words, including projected Q/K/V,
   depthwise causal convolution, SiLU, sigmoid, decay, L2/RMS normalization,
   gated affine DeltaNet state update, RoPE, causal attention and online
   log-sum-exp softmax, output projection, residuals, SwiGLU, final norm and
   LM-head scores.
3. Reversible signed argmax generates an index (first index wins ties).
4. For subsequent generation steps, the index controls an in-circuit static
   vocabulary embedding lookup. Recurrent state, convolution and attention
   KV history are retained as wires. No host model invocation or prefix
   replay between generated tokens.
5. Copy generated indices to clean output wires, then uncompute every
   intermediate operation. Measure only final copied indices (and optional
   final logits). The state is erased at the final uncomputation, so this is
   not indefinite quantum-state retention across separate executions.

Each scalar map is compiled from its local finite-domain truth table, using
X/CX/CCX, not from observed model activations or a whole-network lookup.
A clean match flag controls XOR of the result into a new register. Local
tables have at most 2b input bits (b is the signed word width), and controlled
selection is implemented with CX and CCX. The static coefficients may be
derived classically from model parameters, never from input-specific hidden
activations. The program can accept basis or superposition input; its
reversible execution is not a quantum speedup claim.

The arithmetic uses signed two's-complement words with saturation and
nearest-even rounding at each scalar operation. Norm and quantizer floors
are explicitly tied to the word resolution. Online softmax aggregates scores
and values with successive sigmoid/logaddexp operations. This is a new
low-precision approximation, not the exact V3 floating-point or amplitude
dilation semantics. Fixed-length generation does not stop at EOS. V4
uses a different state representation than V3's heralded amplitude columns.

## Actual trained V3 source (narrow slice)

The runner checks the actual V3 checkpoint SHA256, base revision, and memory
architecture. In slice mode it takes selected layer weights, the first two or
four hidden/MLP coordinates, head zero, a small vocabulary, and learned
calibration, low-rank adapter and quantizer parameters. Static gains and
adapter coefficients are folded offline. Omitted layers/coordinates and
fixed-point floors substantially change the network; neither original V3
capability nor weight completeness is asserted. The initial embeddings and
in-circuit generated-token embedding table are taken from the pretrained
embedding matrix. No native decoder forward supplies a hidden activation.

## Verification levels

- Independent fixed-point numerical reference (matrix-row recurrent state).
- Exact reversible bit-gate interpreter; checks every output and clean
  workspace with no Qiskit dependency.
- Explicit Qiskit circuit with terminal-only measurements, no resets.
- Optional Aer MPS circuit sampling and two-branch superposition; optional
  phase-kickback witness (U, phase on selected output, U inverse, branch H).
  If selected output codes are identical, the phase witness is unavailable.
- Physical QPU and full-size V3 conversion are **not implemented**.

The basis gate interpreter is classical. Aer is a quantum-circuit simulator,
not physical hardware. A basis-state arithmetic circuit implements a
classical function reversibly; the interference test verifies coherent
execution, not quantum advantage. A complete sampled circuit is significantly
more expensive than the bit interpreter. The runner reports saturation and
degenerate output warnings separately from gate parity.

## LRZ commands

Run from the repository root in an allocated environment.

    export PYTHONPATH="$PWD/src:$PWD/scripts:$PYTHONPATH"
    .venv-qcenn/bin/python -m pytest -q tests/test_qwen35_qcoherent.py

Exact resource preflight (no sampled execution):

    .venv-qcenn/bin/python scripts/run_qwen35_qcoherent.py \
      --source synthetic --engine plan --generate 2 --token-only

Execute complete synthetic two-token autoregression through reversible gates:

    .venv-qcenn/bin/python -u scripts/run_qwen35_qcoherent.py \
      --source synthetic --engine basis --generate 2 --token-only \
      --output-dir results/qcoherent-v4-basis

Actual Qwen/V3 narrow weight slice (two layers, two dimensions, four tokens
in the fixed output vocabulary):

    .venv-qcenn/bin/python -u scripts/run_qwen35_qcoherent.py \
      --source v3-slice --engine basis --generate 2 \
      --v3-dir results/qcenn24-qmemory-v3 --device cpu --threads 16 \
      --output-dir results/qcoherent-v4-v3-slice

Optional sampled quantum circuit (begin with one generated token, 8 shots;
this may be expensive, depending on Aer MPS performance):

    .venv-qcenn/bin/python -u scripts/run_qwen35_qcoherent.py \
      --source synthetic --engine aer --generate 1 --shots 8 \
      --threads 16 --phase-witness --save-qpy \
      --output-dir results/qcoherent-v4-aer

After that passes, use --generate 2 and a fresh output directory. Set
--source v3-slice to sample the exact same narrow pretrained-derived graph.
The measured report includes raw counts, logical gates, depth and runtime.
The saved QPY is optional and is excluded from the compact research ZIP.
All execution modes fail closed on resource, parity or identity errors.

## Full 0.8B scaling blocker

For an explicit basis representation, the recurrent state across all 18
DeltaNet layers contains 18 * 16 * 128 * 128 = 4,718,592 scalar words.
At eight bits that is 37,748,736 logical memory qubits if simultaneously
resident, before activation, KV, workspace, output and error correction.
At four bits it is 18,874,368. This is a representation-specific estimate,
not a universal lower bound. SSA history increases space further; the
prototype uncomputes only at the end. Scalar truth tables cost exponentially
in b; a practical full-size compiler requires arithmetic synthesis,
reversible workspace scheduling and likely a different compressed memory
representation. No hardware run or efficiency prediction is justified by
the estimate. V4's bounded experiment is the first correctness milestone.

Next milestones: arithmetic circuits instead of local lookup tables,
tiled reversible workspace and checkpointing, more precision and layers,
a capability-preserving conversion of real pretrained subgraphs, coherent
amplitude/basis interfaces or another compressed representation, full
vocabulary output selection, resource estimates including error correction,
and physical QPU tests. Keep the final V3 checkpoint unchanged.
