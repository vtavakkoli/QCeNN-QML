#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PYTHON="$REPO_ROOT/.venv-qcenn/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: project interpreter not found: $PYTHON" >&2
  echo "Extract this folder directly inside the QCeNN-QML checkout." >&2
  exit 2
fi

exec "$PYTHON" "$SCRIPT_DIR/upload_hf.py" --readme "$SCRIPT_DIR/README.md" "$@"
