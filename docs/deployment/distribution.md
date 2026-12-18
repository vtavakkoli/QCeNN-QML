# Distribution and offline replay

## QCeNN-Laya

Use the [Router guide](../getting-started/laya.md) for offline Typed Decisions or separately supplied text weights. See the [distribution map](../../packages/README.md) before installing the archived CLI. To validate a text release locally, follow the [upload guide](../../qcenn_laya_hf_update/UPLOAD.md). The GitHub workflow verifies the archived report and public inference bundle separately.

## Pinned research snapshots

Start with the model page below. Its pinned Hub revision resolves the original model card, configuration, loader, dependency files and archived metrics. [Source digests](../../evidence/manifests/sources.json) cover inspected reports and selected manifests. Published files were inspected without fetching large weights. Treat historical smoke receipts as historical. Independent end-to-end replay still requires trusted weights and compatible dependencies.

| Model pages with pinned repositories | Files to verify in the downloaded snapshot | Offline entry point |
|---|---|---|
| [QSV-X](../models/attention/qsv-x-v1.md), [QFull](../models/attention/qfull-v2.md), [QMemory](../models/attention/qmemory-v3.md) | release-manifest.json, backbone/config.json, tokenizer, backbone and candidate safetensors, evaluation-summary.json | `python inference.py --verify --device auto` then `python inference.py --prompt "Explain interference." --device auto` |
| [V6.3.2](../models/qcenn32/qcenn32-v6.3.2-release.md) | sha256.json, config.json, coarse code map, evaluation.json | `python infer.py --prompt "the history of" --shots 128`. OTHER cannot be decoded into a specific word |
| [Laya Core](../models/laya/laya-quantum-core.md) | Per-task model.pt and reports, lexical encoding, admissible fields | `python experiments/launch_laya_quantum_core.py --root . --tasks ag-news --request input.json --shots 1024`. Use a JSON object with a state string |
| [V8.8](../models/generative/qcenn-v8.8.md) | qcenn.json, quantum safetensors, local Qwen, both tokenizers, scores.json | `python run.py "Why is the sky blue?"`. Install optional Qiskit and Aer for `--aer` |

Install each snapshot's requirements.txt in an isolated compatible environment before disconnecting. For disconnected installs use a prebuilt wheelhouse with `python -m pip install --no-index --find-links WHEELHOUSE -r requirements.txt`. Verify all recorded hashes before execution. Use `HF_HUB_OFFLINE=1` and a network-disabled process with an empty external cache. Save package versions and a deterministic input/output check. Inspect external code before execution. Never use an untrusted pickle.

## Local export

- [V8.8](../QCeNN_V880.md#standalone-export) requires both completed reports from the same checkpoint and a cached Qwen. `qcenn export --model qcenn-v8.8` maps to `bash scripts/v880.sh check`, verifies scores, stages files and executes an offline smoke test. It needs extra disk space. Distribution as one folder still requires classical Qwen inference. Publishing is a separate action.
- [V6.5](../QCeNN_V650.md) supports a student export with its original runner. Use the [bundle exporter](../../scripts/export_qcenn_v650_hf.py) and [card template](../qcenn_v650_model_card.md) for a distributable candidate. A local export does not imply a public checkpoint.
- [Laya Core](../LAYA_QUANTUM_CORE.md) uses `qcenn export --model laya-quantum-core --run RUN --output NEW_DIRECTORY` and the [card template](../laya_quantum_core_model_card.md). The [Laya software package](../../packages/qcenn-laya/README.md) at [DOI 10.5281/zenodo.25073044](https://doi.org/10.5281/zenodo.25073044) is separately versioned and requires a verified model directory.
- For every future release include the registry ID, exact config, seed, tokenizer/revision, checkpoint and loader SHA-256, dependency lock, offline test, benchmark protocol, limitations, training-only and runtime models, attribution, citation and all redistribution terms. Include [LICENSE](../../LICENSE), [NOTICE](../../NOTICE.md) and [CITATION.cff](../../CITATION.cff). Check third-party weights and dataset permissions separately. Archive a new version only after authorization.
