# Install and check a checkout

For local Typed Decisions and text classification, follow the [QCeNN-Laya Router guide](laya.md) in a separate Python 3.12 environment.

Use a fresh checkout for development. Keep running experiments on the commit and environment that created them. Python 3.10+ is supported. The simulation pins in [requirements-tested.txt](../../requirements-tested.txt) document Python 3.12.14. Choose a compatible interpreter before applying pins.

```bash
python3 -m venv .venv-qcenn
source .venv-qcenn/bin/activate
python -m pip install -e '.[test,accelerated]'
qcenn list-models --family A
qcenn describe --model qcenn-v8.9-quantum-first
qcenn verify --model mnist-exemplar
```

For the full research suite, install the allocation-compatible PyTorch wheel first, then `python -m pip install -e '.[test,accelerated,teacher]' 'transformers==5.25.1'` as in [CPU CI](../../.github/workflows/ci.yml). Individual campaigns can require datasets, pyarrow, threadpoolctl, the Laya SDK or a local tokenizer. Inspect each linked protocol. Python package installation does not supply pretrained checkpoints.

## Small offline examples

```bash
export PY="$PWD/.venv-qcenn/bin/python"
export PYTHONPATH=src:scripts:examples
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
qcenn evaluate --model mnist-exemplar --dataset digits-proxy --classes 01 \
  --train-per-class 1 --test-per-class 1 --shots 128 --iterations 0 \
  --output-dir "$(mktemp -d)"
qcenn generate --model smol-memory --corpus-file tests/fixtures/quantum_sequence.txt \
  --prompt cat --new-tokens 2 --shots 128 --output-dir "$(mktemp -d)"
```

The first exercise uses scikit-learn digits. The second uses a tiny text fixture. Neither exercises a pretrained generative model.

## Route existing launchers

The installed command can discover studies outside a checkout. Run script-backed studies from the matching repository root. Without reinstalling in an existing environment, use `PYTHONPATH=src:scripts:examples "$PY" -m qcenn_qml.cli` in place of `qcenn`. The wrapper honors `PY` in Bash launchers. Use `--dry-run` to inspect arguments or `-- --help` to see native parser options where supported. The wrapper forwards argv without shell interpolation. Some native launchers perform setup before parsing options.

```bash
qcenn train --model qcenn-v8.7 --dry-run --mode quantum --seed 870
qcenn evaluate --model qcenn-v8.8 --benchmark fast50 --dry-run --scoring letter
qcenn verify --model qcenn-v8.9-quantum-first --dry-run
qcenn export --model qcenn-v8.8 --dry-run
```

`verify` means the listed model verifier when present and a named pytest suite otherwise. `export` is local only. An unsupported pairing terminates with an error. For campaigns such as Laya FastEval that train and evaluate together, use the [campaign instructions](../LAYA_FAST50_LRZ.md). For CPU and GPU budgets consult the [LRZ guide](../infrastructure/lrz.md).
