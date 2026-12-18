# Study runners

Run scripts from the checkout root. Find the version first with `qcenn list-models` and inspect its native commands with `qcenn describe --model ID`. Some studies need downloaded models, data or a GPU. Check the linked protocol before launching.

| Task | Entry point or guide |
|---|---|
| Inspect compute resources | [System check](check_qcenn_system.sh) |
| Run bounded studies | [Staged study runner](run_research_studies.sh) · [Study plans](../docs/STAGED_STUDIES.md) |
| Compare attention replacements | [Qwen reference](../docs/QWEN35_REFERENCE_EVAL.md) · [QCoherent](../docs/QWEN35_QCOHERENT.md) |
| Recover V6.3.5 evaluation | [Recovery utility](recover_qcenn32_v636.py) · [Prerequisites](../docs/QCeNN_V636_RECOVERY.md) |
| Check saved experiments | [Evidence verifier](verify_quantum_evidence.py) · [Provenance](../docs/reproducibility/evidence.md) |
| Run the standalone diffusion study | [Launcher](../qd-tests/setup_qdiffusion.py) · [Study guide](../qd-tests/README.md) |

Use [experiments](../experiments) for multi-stage launchers and [tools](../tools) for catalog maintenance. Exporting a local bundle and [publishing to the Hub](../qcenn_laya_hf_update/UPLOAD.md) are separate operations.
