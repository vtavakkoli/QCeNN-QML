#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$0")" && pwd)"
PYTHON="$ROOT/.venv-qcenn/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: project interpreter not found: $PYTHON" >&2
  echo "Run this launcher from a QCeNN-QML checkout with .venv-qcenn created." >&2
  exit 2
fi

cd "$ROOT"
exec "$PYTHON" "$ROOT/upload_hf.py" "$@"
