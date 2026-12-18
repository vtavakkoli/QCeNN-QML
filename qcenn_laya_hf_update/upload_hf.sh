#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}}"
if [[ -z "$python_bin" && -x "$root/.venv-qcenn/bin/python" ]]; then
  python_bin="$root/.venv-qcenn/bin/python"
fi
exec "${python_bin:-python3}" "$root/qcenn_laya_hf_update/upload_hf.py" "$@"
