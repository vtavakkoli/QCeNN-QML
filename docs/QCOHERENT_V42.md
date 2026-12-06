# V4.2 full-width numerical target and reversible arithmetic

V4.1 completed an exact basis-gate verification of the 2-layer, 2-hidden
5-bit slice (66 cases), and the 4-layer, 4-hidden numerical evaluation
reported a 156,358,533-gate resource plan. These are not full-model quantum
execution results.

V4.2 removes all slicing from its explicit streaming **numerical target**:
24 decoder layers, all original text hidden and MLP dimensions, all heads,
learned V3 parameters, full vocabulary, recurrent state and KV cache.
It does not invoke native decoder/mixer forward. Static RoPE coefficients
are obtained from the pinned model's position helper. Numerical evaluation
uses classical FP32 tensor math and optional fixed per-register quantization.
Input embeddings and autoregressive greedy selection are classical boundaries.
The complete coherent quantum circuit has **not** been lowered.

The independent streaming floating reference and V3 expectation emulator
are evaluated on matched held-out WikiText windows. Static scales are
calibrated on separate nonoverlapping windows and saved with a hash. All
24 layer visits must be verified. Default preliminary thresholds compare
fixed vs floating and fixed vs V3: >=85% top-1 agreement, <=25% relative
logit RMSE, <=0.1 increase in NLL. A failure is not promoted to a release.

The new exact signed integer MAC circuit implements modular accumulation
with a ripple adder, sign extension and controlled additions/subtractions.
It uses only CX/CCX and clean ancillas, O(nW) gates, not exponential
scalar truth tables. The arithmetic tests are scoped, not full-model gates.
This primitive still requires integration with scale conversion,
saturation/rounding, nonlinear functions, normalization, attention,
memory and full reversible scheduling.

## LRZ full-width diagnostic

Use a separate worktree and a GPU allocated to you.

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pytest -q tests/test_qcoherent_v42.py

    CUDA_VISIBLE_DEVICES=1 "$PY" -u scripts/run_qcoherent_v42.py \
      --engine numerical --v3-dir ../QCeNN-QML/results/qcenn24-qmemory-v3 \
      --bits 16 --device cuda --weight-cache --threads 16 \
      --calibration-windows 4 --test-windows 4 --seq-len 32 --generate 16 \
      --output-dir results/qcoherent-v42-full-16bit

For the width inventory only, use --engine inventory with a fresh
output directory. --engine quantum deliberately refuses execution:
no full-model quantum fallback is allowed. Resource estimates are for
the declared direct basis-word representation, not universal lower bounds.

The full-model numerical experiment is not a standalone HF model release.
Do not describe it as a fully quantum LLM. No physical QPU, coherence across
all 24 layers, full gate lowering, or quantum advantage is claimed.
