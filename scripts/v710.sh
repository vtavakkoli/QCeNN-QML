#!/usr/bin/env bash
# V7.1 definitions, broader instruction training and frozen-checkpoint evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${PY:-.venv-qcenn/bin/python}
action=${1:-}
export V700_RUN=${V710_RUN:-results/v710-definitions}
case "$action" in
    train)
        shift
        exec bash scripts/v700.sh train --v71 --context 1024 "$@"
        ;;
    chat)
        shift
        : "${V710_RUN:?Set V710_RUN to a new chat run directory}"
        if [[ -z "${CHAT_FILE:-}" ]]; then
            CHAT_FILE=$("$python_bin" -c 'from huggingface_hub import hf_hub_download
print(hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl",
                      repo_type="dataset", revision="bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"))')
        fi
        exec "$python_bin" -u scripts/run_qcenn_v700.py train --chat-file "$CHAT_FILE" --v71 --context 1024 \
            --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac \
            --examples 4096 --validation 128 --steps 8192 --eval-interval 512 \
            --run "$V710_RUN" "$@"
        ;;
    exact|aer|probe)
        exec bash scripts/v700.sh "$@"
        ;;
    fast50)
        shift
        for task in piqa mmlu-pro mmmlu-de mmlu-redux-ok ceval supergpqa mmlu-prox-de; do
            "$python_bin" -u scripts/fast_eval_qcenn_v700.py --run "$V700_RUN" "$@" \
                --task "$task" --limit 50 --output "$V700_RUN/fast50/$task.json"
        done
        ;;
    *) echo "Usage: bash scripts/v710.sh {train|chat|exact|aer|probe|fast50} [options]" >&2; exit 2 ;;
esac
