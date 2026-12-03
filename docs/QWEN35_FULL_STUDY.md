# One-command integrated Qwen study

Run from the repository root with the existing CUDA environment:

```bash
mkdir -p logs
nohup .venv-qcenn/bin/python -u scripts/run_qwen35_full_study.py --gpu 0 --threads 16 --steps 256 > logs/qwen35-full-study.log 2>&1 &
```

Use allocated resources. Authorize GPQA on Hugging Face beforehand or pass
--gpqa-csv with an authorized local Diamond CSV. No packages are installed or
changed. The environment needs pytest, pyarrow, torch, transformers, hub,
qiskit and Aer. No datasets import is needed.

Stages: CUDA preflight, unit tests, FastEval-50 (4 datasets) and held-out
WikiText-2 test (64 windows of 128 tokens) plus prompt generation before
training, 256 temperature-distillation steps with separate validation, then
the same tests with the calibrated variant added. Model revision and available
benchmark manifests are pinned across runs. Train/validation use official
WikiText splits; benchmark answers are never used for training or selection.

Monitor with tail -f logs/qwen35-full-study.log. Each study has its own output
directory, status.json and REPORT.md updated at stage boundaries, summary.json,
stage logs and detailed reports, calibration.json and research-results.zip.
Only logs, JSON and Markdown are archived. COMPLETE means all stages and
benchmarks completed, PARTIAL means a benchmark unavailable, FAILED indicates
a stage error. Caught failures still create reports; forced termination or
machine failure may prevent final archiving. --smoke is a tiny diagnostic.
Neither convergence nor quantum circuit execution is implied by completion.
