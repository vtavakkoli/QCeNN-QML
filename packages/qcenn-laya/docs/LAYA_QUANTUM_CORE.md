# Laya quantum decision core

The fixed lexical embedding supplies data angles to 24–32 wires. Learned parameters bind directly to RY gates. CX parity chains and controlled rotations compute the answer in the circuit. The host decodes terminal counts. Exact circuit marginals provide gradients during classical optimization and a reference for Aer checks. The benchmark uses actual Aer MPS shots for every quantum answer.

The launcher trains on labelled training splits with validation-only width selection. It evaluates a parameter-matched classical control using the same fixed embedding and fitting schedule. Laya is a separate reference. For Banking77 its reference uses a bounded hierarchy of Laya choice calls over all 77 labels. Its result has a different protocol from any previously reported 72-label comparison.

The four tasks can run concurrently on four allocated A30s. Each task receives its own CPU affinity and GPU lease. Use `--gpus 0` for a CPU run. The defaults score 50 test cases per task. Typed Decisions scores all answers from each selected case. Banking77 selects 50 distinct intents for the test while keeping all 77 labels eligible at inference.

```bash
.venv-qcenn/bin/python -u experiments/launch_laya_quantum_core.py \
  --root results/laya-quantum-core-50 --gpus 4 --threads 8 \
  --qubits 24 28 32 --epochs 30 --shots 1024
```

The Python environment needs PyTorch, Qiskit Aer, datasets, huggingface_hub, threadpoolctl and the Laya SDK. Use a fresh output directory. Reports include dataset revisions, case IDs, exact-to-measured circuit checks, accuracy, Brier score against the hard labels and checkpoint hashes. Prediction files retain the count vectors and both reference predictions. A completed diagnostic reports the measured result independently of relative accuracy.

For frozen inference, use the same launcher with `--root results/laya-quantum-core-50 --tasks ag-news --request input.json`. The JSON contains a `state` string. For Typed Decisions add the workflow, question name as `name`, and the original question object as `question`. This path reads the frozen gate parameters and uses terminal counts for the answer.

## Publish the standalone bundle on Hugging Face

From the repository root on LRZ, replace `YOUR_HF_USERNAME` and authenticate with a token with write access using `.venv-qcenn/bin/hf auth login`.

```bash
.venv-qcenn/bin/python scripts/export_laya_quantum_core.py \
  --run results/laya-quantum-core-50 \
  --output results/QCeNN-Laya-Quantum-Core-50 &&
.venv-qcenn/bin/hf upload YOUR_HF_USERNAME/QCeNN-Laya-Quantum-Core-50 \
  results/QCeNN-Laya-Quantum-Core-50 --repo-type model
```

The exporter verifies all four reports and checkpoint and prediction hashes. The output folder includes inference code, runtime requirements, license and citation files, all four checkpoints, and the per-item predictions and shot counts. Its model card reads the metrics from the LRZ report and includes an inference command for the downloaded folder.
