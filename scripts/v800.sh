#!/usr/bin/env bash
# Run from a checkout. Only train and chat8 create new checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts:examples${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${PY:-.venv-qcenn/bin/python}
run=${V800_RUN:-results/v800-definitions}
action=${1:-}
if (( $# )); then shift; fi
runner=scripts/run_qcenn_v800.py
case "$action" in
    train)
        data=$(mktemp)
        trap 'rm -f -- "$data"' EXIT
        "$python_bin" examples/v680_definitions.py > "$data"
        "$python_bin" -u "$runner" train --chat-file "$data" --run "$run" "$@"
        ;;
    chat8)
        : "${V800_RUN:?Set V800_RUN to a new chat run directory}"
        if [[ -z "${CHAT_FILE:-}" ]]; then
            CHAT_FILE=$("$python_bin" -c 'from huggingface_hub import hf_hub_download
print(hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl",
                      repo_type="dataset", revision="bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"))')
        fi
        exec "$python_bin" -u -m torch.distributed.run --standalone --nproc-per-node=8 \
            "$runner" train --run "$run" --chat-file "$CHAT_FILE" --device cuda --threads 4 \
            --context 128 --examples 4096 --validation 128 --steps 4096 --batch 32 \
            --eval-interval 256 --lr 0.001 --seed 800 "$@"
        ;;
    exact|aer|probe|fast50)
        if [[ ! -f "$run/candidate.pt" || ! -f "$run/training.json" ]]; then
            echo "Missing V8.0 run $run. Train first or set V800_RUN." >&2
            exit 2
        fi
        case "$action" in
            fast50)
                task=${V800_TASK:-piqa}
                exec "$python_bin" -u scripts/fast_eval_qcenn_v700.py --v800 --run "$run" \
                    --output "$run/fast50-$task.json" "$@" --task "$task" --limit 50
                ;;
            probe) exec "$python_bin" -u "$runner" probe --run "$run" --engine exact "$@" ;;
            *) exec "$python_bin" -u "$runner" generate --run "$run" "$@" --engine "$action" ;;
        esac
        ;;
    *) echo "Usage: bash scripts/v800.sh {train|chat8|aer|exact|probe|fast50} [options]" >&2; exit 2 ;;
esac
