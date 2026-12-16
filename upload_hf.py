#!/usr/bin/env python3
"""Root entry point for the QCeNN-Laya Hugging Face uploader.

Invoke with .venv-qcenn/bin/python. The implementation and model card remain
in qcenn_laya_hf_update/.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED_ENV = ROOT / ".venv-qcenn"

if not EXPECTED_ENV.is_dir():
    raise SystemExit(
        f"Project environment not found: {EXPECTED_ENV}\n"
        "Create or restore .venv-qcenn before uploading."
    )

if Path(sys.prefix).resolve() != EXPECTED_ENV.resolve():
    raise SystemExit(
        "Wrong Python environment. Run this script with:\n"
        '  .venv-qcenn/bin/python upload_hf.py --run-dir "$OUT" --qubits 8'
    )

sys.path.insert(0, str(ROOT))
from qcenn_laya_hf_update.upload_hf import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
