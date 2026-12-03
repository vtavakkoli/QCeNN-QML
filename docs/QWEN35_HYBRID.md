# Qwen3.5 QCeNN-24 hybrid study

The six full-attention kernels use learned signed 2/3/4/8-bit fake quantization,
RMS scales, head/feature gains, learned clipping, head temperatures, shared
low-rank Q/K feature adapters and output adapters. The eighteen DeltaNet
kernels use the same trainable quantization plus learned write/decay gates,
with an independent causal matrix-state recurrence, solved in bounded chunks.
Existing projections, conv, RoPE, output gating, residuals and MLPs are frozen.
No native full attention/delta fallback is used for targeted layers.
This is differentiable classical emulation; these new multi-bit and delta
kernels have **not** been translated to measured quantum circuits. Matrix-state
storage, triangular solves, value aggregation and adapters are classical.

The runner requires the existing PyTorch/CUDA/Transformers/PyArrow/pytest
environment, does not install anything, and pins the same Qwen revision as
the preceding study. It checks the unquantized independent recurrence against
native Qwen before training and aborts on parity failure. Unit tests check
chunked/sequential parity, causal prefix invariance, finite gradients and LR.

Training: 2,000 full-only steps, then 3,000 delta steps with the trained
full-attention replacements enabled, then 5,000 joint steps. Cosine LR
0.01 to 0.0005 for full attention; DeltaNet uses a separate experimental
0.1 to 0.005 schedule with cosine progress exponent 1.5 (slower initial decay);
joint fine tuning remains at 0.0005. Set --delta-lr-start, --delta-lr-end and
--delta-lr-power independently. For the previous schedule use
--delta-lr-start 0.01 --delta-lr-end 0.0005 --delta-lr-power 1.
The high DeltaNet LR is an experiment, not a validated improvement; keep
validation-based selection and monitor loss for instability.
Default patience: 5 validation evaluations without improvement. Use
--patience 0 for the entire budget. Train/validation use separate official
WikiText splits, with a separate held-out test. Validation KL selects the best
all-24 checkpoint, including the initial checkpoint if no improvement.
Default 4-bit encoding, rank 8, 4096 training windows, 64 validation windows,
128 tokens/window. The script compares baseline, original ternary QCeNN-6,
untrained hybrid-24, trained full-only, trained delta-only and trained hybrid-24
on paired FastEval-50, WikiText-2 and a 512-token generation test. GPQA requires
authorized access; --gpqa-csv supports a local authorized file. The runner
can pin a previous benchmark manifest with --benchmark-manifest.

```bash
mkdir -p logs
nohup .venv-qcenn/bin/python -u scripts/run_qwen35_hybrid_study.py --gpu 0 --threads 16 > logs/qwen35-hybrid.log 2>&1 &
```

Use --smoke for a short plumbing diagnostic. Use an allocated GPU and threads.
Results are saved in results/qwen35-hybrid-TIMESTAMP, including REPORT.md,
summary.json, status.json, training/initial.pt, training/trained.pt and
research-results.zip. ZIP contains JSON, markdown and logs by default;
--include-checkpoint includes the small trained adapter checkpoint. Full
backbone weights are never written. PARTIAL indicates unavailable benchmarks;
FAILED indicates a stage error. Model integration and long GPU training are
not yet validated on LRZ. Cache and padded batch support are not implemented.
