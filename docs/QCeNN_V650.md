# QCeNN V6.5.0 — progressive quantum decoder conversion

Start from the actual previously trained QCeNN-24 hybrid Qwen3.5-0.8B reference. Default SHA256 5be475f4739af8279fa0aa5d34766fe3493f68b70a1616b01491749d18940b0f; original revision 2fc06364715b967f1860aea9cf38778875588b17. No automatic native teacher substitution. The existing hybrid forward is used offline to record real decoder boundary activations and top-k token targets on instruction data. Dolly JSONL is fetched once at a pinned revision by the existing QFull helper (no streaming); local authorized equivalent supported. Training-only fixed random projections compress 25 teacher boundaries. Stage 0 trains quantum readout of final teacher layer. Stages 1..24 remove one teacher decoder layer at a time (last to first), replacing it with a two-round RY/CX quantum layer. Stage 25 removes the teacher embedding bridge and fine-tunes the entire independent quantum token model. This is **compressed distillation**, not exact weight-preserving layer replacement. Cached prefix features represent teacher execution on the full training prefix; final quantum input uses the declared rolling context. The vocabulary remains the tokenizer ID range (possibly reserved IDs). No input-dependent ngram prior, classical transformer, neural head, or classical learned inference fallback. The token table contains static gate angles, not a classical hidden-state embedding forward. Training optimizer and exact statevector simulation are classical computations.

Default 6/8 memory qubits, full token output uses ceil(log2(vocabulary)) wires, plus one clean vocabulary-boundary flag for non-power-of-two vocabularies, total <=32. Terminal-measurement circuit for each next token, token history is re-encoded as gates; no single coherent multi-token circuit or physical QPU claim. Actual full-width Aer sampling optional; segment verification is simulator-only, QPY export includes entire next-token circuit. Tests cover exact full-circuit probability parity for non-power-of-two vocabularies, gradients and stage boundary. No release without actual full circuit evidence, quality gates and independently matched teacher evaluation. All validation results used for selection are development metrics. FastEval-50 uses 7 tasks, same existing source adapters, mean answer token likelihood and secondary letter score, explicit rolling context (default 64), not official leaderboard. The previous hybrid's published/recorded scores cannot be claimed matched unless exact same question manifest, scoring and context are used. This initial compressed student is likely far weaker than the teacher; performance is unknown. Stage gates can be enforced with --strict-stages; default continues research-only to obtain final candidate. All stage checkpoints retained. 

```bash
PYTHONPATH=src:scripts timeout -k 5s 120s .venv-qcenn/bin/python -m pytest -q tests/test_qcenn_v650.py
.venv-qcenn/bin/python experiments/launch_qcenn_v650.py --root results/qcenn-v650-full --preflight

mkdir -p logs
nohup .venv-qcenn/bin/python -u experiments/launch_qcenn_v650.py \
  --root results/qcenn-v650-full --gpus 8 --cpus 320 --qubits 6 8 \
  --replicates 4 --examples 128 --validation 32 --context 16 \
  --stage-steps 32 --final-steps 256 --batch 32 --limit 50 --full-aer \
  > logs/qcenn-v650-full.log 2>&1 &

watch -n 5 bash experiments/monitor_qcenn_v650.sh \
  results/qcenn-v650-full logs/qcenn-v650-full.log
```

The launcher first checks `results/qwen35-hybrid-20261203-211247/training/trained.pt`, then looks for matching checkpoints under local results directories. It accepts a candidate only when its SHA-256 matches. Pass `--teacher-checkpoint` when the checkpoint is stored elsewhere. Preflight checks inputs without creating the run directory or using GPUs. A normal launch writes its startup phase and any teacher or GPU allocation error to `pipeline-report.json`. Use a fresh run directory for a new attempt.

Preparation uses one GPU, eight trials run concurrently, and seven benchmark workers and one verification worker run after selection. Run a small smoke first (`--gpus 1 --qubits 6 --replicates 1 --examples 4 --validation 2 --stage-steps 1 --final-steps 2 --batch 4 --tasks piqa --limit 2`). Use `--prepared-from` to reuse a compatible cache. When using a cache, also pass `--teacher-checkpoint` to enable matched teacher benchmarks. Full-width Aer can be run separately under an external timeout to avoid delaying fast eval.

```bash
PYTHONPATH=src:scripts timeout -k 10s 900s .venv-qcenn/bin/python -u scripts/run_qcenn_v650.py verify --root results/qcenn-v650 --device cpu --threads 16 --full-aer --shots 1024
PYTHONPATH=src:scripts .venv-qcenn/bin/python scripts/run_qcenn_v650.py generate --root results/qcenn-v650 --device cpu --prompt 'Explain quantum computing.' --new-tokens 64
```

The V6.5 candidate is not yet a quality-preserving converted LLM. LRZ integration, full-width transpilation/runtime, teacher hooks and quality must be verified before claims. No prior checkpoint is modified.

Near-identity quantum blocks cancel their forward/inverse CNOT rings at zero angles; all teacher boundaries use one fixed projection. The final token table starts from projected teacher input embeddings on observed training IDs; the static trainable readout angles are initialized with unconditional training-token bit counts. No teacher-dependent feature or statistical probability prediction remains during inference. Export automatically writes `standalone/` with only the quantum parameters, tokenizer, minimal configuration and inference source (no training data or teacher weights). 

```bash
cd results/qcenn-v650/standalone
PYTHONPATH=src:scripts /absolute/path/to/.venv-qcenn/bin/python scripts/run_qcenn_v650.py generate --root . --device cpu --prompt 'Explain quantum computing.' --new-tokens 64
# Actual full next-token Aer circuits, expensive; begin with one token:
PYTHONPATH=src:scripts timeout -k 10s 900s /absolute/path/to/.venv-qcenn/bin/python scripts/run_qcenn_v650.py generate --root . --device cpu --engine aer --new-tokens 1
```

When the original teacher checkpoint is supplied, the launcher also runs the seven matched teacher evaluations in parallel (same shuffled items, exact same rolling context and continuation token scoring). The full teacher is loaded **only** by the separate comparison workers. The paired accuracy drop gate defaults to at most 2 percentage points on all 350 items; an exact unadjusted McNemar statistic is descriptive. Use `--skip-teacher-eval` for a faster preliminary diagnostic; this cannot pass the knowledge-retention gate. The original full-context benchmark numbers are not automatically comparable. Full-token QPY export is independent of the teacher; actual full-width sampling is optional, and skipping it keeps the circuit gate unverified. For a full development-gate run pass `--full-aer` (may be expensive). The exported student checks all recorded file hashes and binds its token rotation table once during restore.

Full-width Aer agreement checks leading and trailing token-code marginals plus all individual bit marginals against separately simulated exact quantum trajectories (8,192 reference draws); invalid measured token IDs fail. This is a sampled diagnostic, not exhaustive full-vocabulary parity. Benchmark manifests and the exact shuffled question/choice/gold hashes are matched. Individual evaluation timeouts preserve other completed workers. Full deployment remains blocked pending confirmatory data and hardware evidence.

## Package the standalone Hugging Face model

Run from the checkout after V6.5 writes its `standalone/` folder. Adjust the run directory to the LRZ result you intend to publish. The exporter packages the selected stage-25 checkpoint, tokenizer, inference code, runtime requirements, notices, and available benchmark and circuit reports. The upstream tokenizer license is retrieved at its pinned revision. Missing evaluations and the original run status appear in the model card.

```bash
(
  set -e
  .venv-qcenn/bin/python scripts/export_qcenn_v650_hf.py \
    --run results/qcenn-v650 --output results/QCeNN-Qwen35-0.8B-V650
  HF_USER=$(.venv-qcenn/bin/python -c \
    'from huggingface_hub import HfApi; print(HfApi().whoami()["name"])')
  .venv-qcenn/bin/hf upload "$HF_USER/QCeNN-Qwen35-0.8B-V650" \
    results/QCeNN-Qwen35-0.8B-V650 --repo-type model
)
```

Sign in with a write-enabled token before uploading. The uploaded model card includes a one-token Aer inference command. The bundle preserves diagnostic status, including a partial run, and carries no teacher weights or activation caches.

### Faster independent verification (same trained weights)

The next-token circuit uses explicit Walsh-Hadamard/Gray-code RY/CX multiplexors instead of thousands of separately synthesized controlled rotations. Boundary corrections retain a reversible clean flag and closed MCX gates. Segment results are written before full-width transpilation and sampling, and logs identify the actual phase. Existing exact circuit parity tests must be rerun. Launchers now request up to 32 verifier threads within their assigned CPU slice (configurable via --verify-threads). Full-width CPU statevector execution may still be costly and some transpilation phases may be serial. Optional MPS is an alternative, not a guaranteed speedup. GPU Aer requires a GPU-enabled Aer build and allocated unused GPU. Independent verification never writes into an active run if --verify-output points at a fresh directory.

```bash
PYTHONPATH=src:scripts OMP_NUM_THREADS=32 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
timeout -k 10s 900s .venv-qcenn/bin/python -u scripts/run_qcenn_v650.py verify \
  --root results/qcenn-v650-full --verify-output results/qcenn-v650-verify-fast \
  --device cpu --threads 32 --aer-method statevector --full-aer --shots 1024
```

A separate result is not automatically merged into an already running pipeline report. The verification patch does not change trainable parameters or training architecture. Full-width LRZ runtime remains unverified.

### Generation quality correction (existing weights unchanged)

Generation now defaults to the actual training context from the exported manifest; explicitly overriding it emits a warning. A JSON token trace is optional, including sampled-token and EOS probabilities, raw special tokens and finish reason. No EOS suppression or classical answer fallback. Example:

```bash
PYTHONPATH=src:scripts .venv-qcenn/bin/python scripts/run_qcenn_v650.py generate --root results/qcenn-v650-full/standalone --device cpu --prompt 'What is artificial intelligence?' --new-tokens 64 --trace-output results/qcenn-v650-full/generation-trace.json
```

New preparation no longer forcibly appends EOS to uniformly sampled assistant targets (the original sparse cache overrepresented EOS); `--all-targets` explicitly includes all eligible assistant tokens and may require substantially more memory/storage. Existing caches and checkpoints are unchanged. Fixing context and sampling does not establish language quality; the extreme compressed state and shallow readout are architectural limitations. Use new cache and fresh run for any later retraining, and report the original failure rather than overwrite it.
