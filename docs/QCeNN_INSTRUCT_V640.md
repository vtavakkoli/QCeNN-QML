# QCeNN-Instruct V6.4.0
A new token-level hybrid instruction model, **not** a conversion of V6.3.9 byte weights. Frozen SmolLM2-135M-Instruct, trainable final-hidden-state 4/6-qubit RY/CX expectation residual, matched classical adapter and unmodified backbone. Exact differentiable statevectors run on ordinary GPUs. Assistant-only supervised cross-entropy on UltraChat train_sft; separate test_sft used for adapter selection. Model/dataset revisions resolved and recorded. Benchmark questions are never used for adapter training; pretrained contamination unknown. Four actual Aer terminal-shot circuit checks, separate from benchmark inference.

Run on allocated free GPUs. Dependencies: torch, transformers, datasets, huggingface_hub, qiskit, qiskit-aer, numpy and existing reference evaluator dependencies/data access. No remote code. Default eight independent training trials (4/6 qubits x two seeds x quantum/classical), 128 steps, 1024 training conversations, 64 validation conversations, 256 tokens. Seven benchmark workers plus Aer validation run concurrently after selection. Each task loads the existing repository's official-source adapter, samples 50 with seed 12345, scores answer text and letters. This is diagnostic, not standard leaderboard evaluation. Timeouts bound process execution, no successful runtime guarantee. If access to a benchmark is denied, the pipeline fails explicitly; completed trial outputs remain. Fresh run directory required.

```bash
PYTHONPATH=src:scripts .venv-qcenn/bin/python -m pytest -q tests/test_instruct_v640.py
mkdir -p logs
nohup .venv-qcenn/bin/python -u experiments/launch_qcenn_instruct_v640.py --gpus 8 --cpus 1000 --examples 1024 --steps 128 --batch 4 --limit 50 > logs/instruct-v640.log 2>&1 &
```
For a smaller smoke run use a new --root, --gpus 1 --qubits 4 --replicates 1 --examples 32 --validation 8 --steps 4 --batch 2 --tasks piqa --limit 2. For chat after selection:
```bash
PYTHONPATH=src:scripts .venv-qcenn/bin/python scripts/run_qcenn_instruct_v640.py generate --root results/qcenn-instruct-v640 --kind quantum --prompt 'Explain photosynthesis in three sentences.' --new-tokens 64
```
The residual is only at the final hidden state; it does not replace transformer attention or its KV cache. An improved benchmark result is not proof of quantum advantage. No full QPU execution; real language competence derives primarily from the frozen pretrained backbone. This implementation has not been run on LRZ yet.

FastEval reuses one backbone forward per candidate batch across all three variants. The eighth evaluation worker also records assistant-token validation loss for the unmodified model and both selected adapters, three qualitative greedy chat examples, and an explicit Aer Z-expectation agreement flag (0.08 max absolute sampling-error threshold). These validation results are not an untouched instruction test.\n
## Recover from streaming cleanup failure

If all three prepared files exist and the old launcher remains in preparation, stop only that launcher with SIGTERM and verify its child processes and GPU leases are gone. Use a fresh destination. Recovery validates both file hashes, pinned model/dataset revisions, row counts, token boundaries, prompt-hash uniqueness across splits and copied manifest hash. The original run is not modified. No dataset streaming is performed in this mode.

```bash
nohup .venv-qcenn/bin/python -u experiments/launch_qcenn_instruct_v640.py --root results/qcenn-instruct-v640-recovered --prepared-from results/qcenn-instruct-v640 --gpus 8 --cpus 1000 --examples 1024 --validation 64 --max-length 256 --steps 128 --batch 4 --limit 50 > logs/instruct-v640-recovered.log 2>&1 &
```
Only use the new root for generation once selection.json exists. Benchmark data downloads and pretrained checkpoint loading still require cached files or network access.
