# Migration to the research catalog

## Current entry points

Run these commands from the repository root. Update saved jobs that previously used a root script. Existing model paths, output directories and Python imports are unchanged.

| Former root file | Current command |
|---|---|
| `recover_qcenn32_v636.py` | `python scripts/recover_qcenn32_v636.py run --help` |
| `setup_qdiffusion.py` | `python qd-tests/setup_qdiffusion.py setup` |
| `upload_hf.py` | `python qcenn_laya_hf_update/upload_hf.py --card-only` |
| `upload_hf.sh` | `bash qcenn_laya_hf_update/upload_hf.sh --run-dir latest --qubits 8` |

The [upload commands](../../qcenn_laya_hf_update/UPLOAD.md) default to a dry run. The [visibility](../benchmarks/laya-visibility.md) and [structured](../benchmarks/laya-v0.8.md) studies are on main. Their [pilot scores](../../results/summaries/laya-v0.8-pilot.csv) live alongside other curated results. For an exact replay of the previous tree use [8b1b19c](https://github.com/vtavakkoli/QCeNN-QML/tree/8b1b19c02f4b9b5b52fd5ae41a402a8acd930f0c) in a separate checkout.

## Original catalog migration

The original catalog migration left the source layout intact. The former [root guide](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md) remains available at its immutable revision. Current guides are indexed under [docs/models](../README.md). Code routing is additive. Model-specific training, generation, evaluation and distribution stay beside the existing implementations. Check [naming](naming-conventions.md) and [versions](versioning-policy.md) before extending them.

## Update an idle checkout

```bash
git status --short
git fetch origin
git switch main
git pull --ff-only origin main
export PY=.venv-qcenn/bin/python
export PYTHONPATH=src:scripts:examples
"$PY" -m qcenn_qml.cli list-models --family F
```

Keep any local edits intact. With a running experiment use `git worktree add --detach ../qcenn-review origin/main` and a separate environment instead. For frozen studies that verify the original source hash, keep that commit checked out until completion. Never alter receipts to accommodate source changes.

| Preserved entry point | Run setting | Registry ID |
|---|---|---|
| `bash scripts/v860_sentence.sh` | V860_SENTENCE_RUN | qcenn-v8.6-sentences |
| `bash scripts/v870.sh` | V870_RUN | qcenn-v8.7 |
| `bash scripts/v880.sh` | V880_RUN | qcenn-v8.8 |
| `bash scripts/v890.sh` | V890_RUN | qcenn-v8.9-hybrid |
| `bash scripts/v890_quantum.sh` | V890Q_RUN | qcenn-v8.9-quantum-first |

For V8.6 and V8.7, use plain `setup` with the appropriate trusted ZIP if training.json is missing. The first accepts a model directory or its parent. The V8.9 launchers expect the selected child run for generation. Preserve the recorded cache and tokenizer. For V8.8 use the [local verification procedure](../QCeNN_V880.md#standalone-export). The command `check` never uploads a bundle.

## Reversibility

Use an isolated checkout of `354926dde814e8552347da0353b10c4b94077038` for pre-migration replay. To reverse a change in shared history, revert the relevant commits in reverse dependency order through ordinary review. Keep archived tags and branch tips intact.
