# Python distributions

Choose one environment per distribution. The legacy CLI and the Router share a distribution name and a Python import path.

| Use | Install from the checkout root | Documentation |
|---|---|---|
| Current Router 1.1.0, Python 3.12 | `python -m pip install ./qcenn_laya_hf_update` | [Local inference](../docs/getting-started/laya.md) |
| Archived CLI 1.0.0 | `python -m pip install ./packages/qcenn-laya` | [Verified bundle format](qcenn-laya/README.md) |
| Research CLI and circuits | `python -m pip install -e '.[test,accelerated]'` | [Setup](../docs/getting-started/setup.md) |

The [Typed Decisions checkpoints](../laya-v090/verified) live in the checkout. The text classifiers need separately fitted or downloaded weights.
