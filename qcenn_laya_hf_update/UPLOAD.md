# Publish QCeNN-Laya text checkpoints

Use the [uploader](upload_hf.py) from the QCeNN-QML checkout root. Install the [Router dependencies](requirements.txt) in a Python 3.12 environment. The default is a local dry run. No login is needed for validation.

```bash
python -m pip install -r qcenn_laya_hf_update/requirements.txt
python qcenn_laya_hf_update/upload_hf.py --card-only
python qcenn_laya_hf_update/upload_hf.py --run-dir latest --qubits 8
```

The [shell launcher](upload_hf.sh) accepts the same flags. It uses `PYTHON_BIN`, the active virtual environment, `.venv-qcenn/bin/python` or `python3`, in that order.

## Choose a run

`latest` selects the most recently modified directory with the requested checkpoint and summary pairs under `results/text7-*` or `results/text8-*`. The uploader checks file sizes and available width metadata after selection. Use an explicit directory to pin an older run.

| Standard task | Required files for the selected encoder |
|---|---|
| AG News | `ag.npz`, `ag-encoder.npz`, `ag-summary.json` |
| Banking77 | `bank-hash.npz`, `bank-hash-summary.json` |

Keep the corresponding original and fresh JSON records and source metadata for audit. Use separate directories for alternative encoders. Inspect the dry-run listing for unrelated files. Supply `--source-commit` with the training revision when publishing from a different checkout.

## Publish after review

Use an existing `hf auth login` in the same `HF_HOME` or a write token in `HF_TOKEN`. Keep credentials outside the checkout. The default account is `vtava`. For a different existing repository, set both `--repo-id` and `--expected-user`.

Set `OUT` to the reviewed directory before running these commands.

```bash
unset HF_HUB_OFFLINE
hf auth whoami
python qcenn_laya_hf_update/upload_hf.py --run-dir "$OUT" --qubits 8
python qcenn_laya_hf_update/upload_hf.py --run-dir "$OUT" --qubits 8 --push
```

A push stages the public inference files and writes a manifest under `text-experiments/8q/<run-id>/`. The Router discovers that release through `text-experiments/8q/current.json`. Choose a new `--run-id` to avoid overwriting an existing run. Use `--card-only --push` to refresh just the model card and inference files. Both publish modes remove legacy cluster instructions from the Hub. The archived Typed Decisions bundle has a [separate release script](../laya-v090/publish_hf.py).
