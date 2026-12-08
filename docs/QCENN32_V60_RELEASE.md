# V6.0 final-model qualification and Hugging Face release

Two measured layer-0 profiles are available from the December 8, 2026
experiments:

| Profile | Report | Block | Base/critical shots | Hidden RMSE | Teacher NLL delta |
|---|---|---:|---:|---:|---:|
| quality | H60-State | 32 | 131072 | 0.02231255 | -0.02564430 |
| efficient | H60-B8 | 8 | 65536 | 0.03447125 | -0.01774311 |

These are single-prediction diagnostics with only the first decoder
layer converted. Neither is yet a validated 24-layer model. The two
profiles are independent; do not combine B8 and State without measuring
that new policy. The final pipeline reuses the successful original
report, replicates that exact policy with a new seed, and validates
2/4/8/12/16/24 layers, then the held-out 24-layer model (default 112
predictions, 16 distinct 8-token WikiText-2 windows). It fails closed
on a quality or resource gate. Plan mode makes no sampled executions.

Use a separate worktree from origin/main if V5.9 is still running.
Set PY to your existing Python executable, PYTHONPATH=src:scripts, and
use only allocated free GPUs/CPUs. The following large caps are
illustrative **planning** limits, not recommended compute budgets:

    "$PY" experiments/run_qcenn32_v60_final.py --root results/qcenn32-v60-quality-plan --profile quality --prior-root results/qcenn32-v60-H60-State --gpu 4 --cpus 32 --cpu-offset 128 --shot-cap 1000000000000000 --circuit-cap 5000000000 --lookup-cap 1000000000000 --total-shot-cap 2000000000000000 --total-circuit-cap 10000000000 --total-lookup-cap 2000000000000

Read pipeline-report.json and review all estimates. Use a fresh output
root, authorized budgets, and --execute to perform real sampling.
The final held-out evaluation is likely very expensive; storage for
the JSONL audit and SQLite checkpoint must be sufficient. No QLM2
execution or throughput guarantee is made by this source release.

## Export and publish

Only a pipeline status FULL_MODEL_EVALUATION_VERIFIED permits export.
The exporter verifies all stage reports, saved logit hashes, recomputed
NLL/perplexity/agreement, raw sampled counts, decoded integer table,
source hashes and the exact local V3 safetensors checkpoint. Hidden-state
gates are checked from recorded reports; V6.0 does not save hidden
tensors, so this is not an independent recomputation of hidden tensors.
The exporter includes committed runtime source, adapter/calibration
weights, provenance and evidence digests, not the original Qwen
weights or giant raw logs.

    "$PY" experiments/export_qcenn32_v60_hf.py --pipeline results/qcenn32-v60-quality-final/pipeline-report.json --output releases/QCeNN-Qwen3.5-0.8B-V6-Quality

Review the bundle before publishing. The original QCeNN license,
NOTICE and CITATION are retained. The separately downloaded Qwen
base remains governed by its original license. This is a custom
research runtime, not a native Transformers AutoModel checkpoint.
Use a Hugging Face write token via the local CLI:

    hf auth login
    hf repo create vtava/QCeNN-Qwen3.5-0.8B-V6-Quality --repo-type model
    hf upload vtava/QCeNN-Qwen3.5-0.8B-V6-Quality releases/QCeNN-Qwen3.5-0.8B-V6-Quality . --repo-type model

Alternatively the exporter supports --publish --repo-id NAME with a
fresh output directory, using HfApi and refusing to overwrite an
existing repo. Do not expose credentials in commands, logs or files.

The bundled experiments/predict_qcenn32_v60.py supports actual full
24-layer next-token inference with preflight resource caps. It defaults
to planning; --execute is required for measurement. This is expensive
research inference, not interactive chat or a physical-QPU model.
