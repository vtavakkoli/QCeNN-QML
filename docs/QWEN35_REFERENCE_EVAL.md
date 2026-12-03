# Freeze and re-evaluate the original QCeNN-24

The reference is the original completed 10,000-step run
results/qwen35-hybrid-20261203-211247/training/trained.pt,
SHA256 5be475f4739af8279fa0aa5d34766fe3493f68b70a1616b01491749d18940b0f.
The runner also requires its prior evaluation/report.json and training/report.json.
It checks the previous evaluation hash and exact base revision. It never trains.
Do not select the newest run automatically: that may be the high-LR experiment.

Run from the existing LRZ environment with HF_TOKEN or hf auth login.
Do not paste tokens into source, command-line flags, or logs.

    export PYTHONPATH="$PWD/src:$PYTHONPATH"
    mkdir -p logs
    nohup .venv-qcenn/bin/python -u scripts/evaluate_qwen35_reference.py \
      --run-dir results/qwen35-hybrid-20261203-211247 \
      --output-dir results/qwen35-reference-eval \
      --threads 32 --limit 50 --upload \
      > logs/qwen35-reference-eval.log 2>&1 &

Use CUDA_VISIBLE_DEVICES for your allocated GPU. The private Hugging Face repo
defaults to the authenticated user's namespace and a name containing the
checkpoint hash. --hf-repo overrides it; --public explicitly allows public
publication. The adapter-and-code bundle contains exact trained.pt,
adapter.safetensors, pinned base reference, loader, license, prior aggregate
results and new aggregate results plus original qualitative prompts.
It is not a standard PEFT adapter or a standalone AutoModel checkpoint.
No duplicate base weights are uploaded; obtain them under their upstream terms.
Raw benchmark prompts, responses and restricted labels are not uploaded.
Non-GPQA paired per-item metric rows are included. The reference is copied
locally before the lengthy evaluation; an upload can be retried later.
An upload failure produces exit code 3 and hf-upload.json.
The local report contains per-item scores and row IDs, not copied datasets.
If upload fails, retry without rerunning:

    .venv-qcenn/bin/python scripts/evaluate_qwen35_reference.py \
      --output-dir results/qwen35-reference-eval --upload-only

Optional IFEval requires the official Google Research checker
(instruction_following_eval/evaluation_lib.py) and its dependencies in
the existing environment. Pass --ifeval-root /path/to/google-research.
Without that checker, IFEval is UNAVAILABLE, not scored using fake heuristics.
GPQA requires authorized access or --gpqa-csv. C-Eval uses labelled validation;
MMLU-Redux uses only error_type=ok; INCLUDE uses lite subsets; MMLU-ProX and
Global PIQA use named language subsets. All are reported separately.
Full option-text likelihood is primary (mean log probability per token),
shuffled answer-letter likelihood secondary; limited thinking generation is
a separate diagnostic. HMMT uses normalized final-answer exact match, not
symbolic MathArena evaluation. No long-context/agent official score is
claimed; full attention is quadratic and the current recurrent wrapper lacks
cache support. The run uses fresh WikiText offsets after the original prefix.
Default generation uses no cache and can be slow; --thinking-limit 0 disables
MC thinking diagnostics, --generate 128 reduces generation budget.
This is a paired exploratory sample, not the published full benchmark protocol.


## Multi-GPU evaluation (no training)

Use one independent model replica per allocated GPU. The launcher divides tasks,
qualitative prompts and the single WikiText evaluation among workers with
heuristic load balancing; each task still uses the same fixed question seed
and both models on the same GPU. No distributed gradient or model sharding.
No GPU is claimed unless explicitly listed. Existing CUDA_VISIBLE_DEVICES is
honored as an allowlist. Example with four allocated GPUs:

    nohup .venv-qcenn/bin/python -u scripts/evaluate_qwen35_reference_parallel.py \
      --gpus 1,2,3,4 --threads-per-gpu 8 \
      --run-dir results/qwen35-hybrid-20261203-211247 \
      --output-dir results/qwen35-reference-parallel \
      --limit 50 --thinking-limit 5 --thinking-tokens 256 \
      --generate 512 --wiki-windows 64 --seed 12345 --upload \
      > logs/qwen35-reference-parallel.log 2>&1 &

Use a fresh output directory and do not assign GPUs occupied by other jobs.
GPU numbers refer to allocated physical IDs or UUIDs, not reindexed CUDA
indices. Each worker uses cuda:0 in its own masked environment. The parent
checks checkpoint and source identity, merges results exactly once and
exports/uploads once. Partial worker results and failures are explicit.
Per-worker logs and reports are retained locally. Check parallel-status.json
for GPU assignments and exit codes. Speedup depends on task lengths, generation,
CPU availability, memory and dataset access; not a measured scaling result.
