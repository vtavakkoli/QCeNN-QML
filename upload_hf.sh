#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR"
PYTHON="$REPO_ROOT/.venv-qcenn/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: project interpreter not found: $PYTHON" >&2
  echo "Extract this folder directly inside the QCeNN-QML checkout." >&2
  exit 2
fi

exec "$PYTHON" "$REPO_ROOT/upload_hf.py" --readme "$REPO_ROOT/hf_model_card/README.md" "$@"
