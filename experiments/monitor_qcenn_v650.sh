#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

run_dir=${1:-results/qcenn-v650-full}
launcher_log=${2:-logs/qcenn-v650-full.log}
pipeline_report="$run_dir/pipeline-report.json"

printf '=== PIPELINE ===\n'
if [[ -f "$pipeline_report" ]]; then
    jq '{status, phase, stages, error, inputs, allocated_cpu_slots}' "$pipeline_report"
else
    printf 'Waiting for pipeline report at %s. Check the launcher log below.\n' "$pipeline_report"
fi

printf '=== CONVERTED LAYERS ===\n'
for report in "$run_dir"/q*-s*/report.json; do
    trial=${report%/report.json}
    jq -r --arg trial "${trial##*/}" '
        [$trial, .status, (.stages | length),
         (.stages[-1].replaced_decoder_layers // 0),
         (.stages[-1].teacher_bridge // false), (.stages[-1].best_nll // "-")] | @tsv
    ' "$report"
done

printf '=== BENCHMARKS ===\n'
for report in "$run_dir"/{eval,teacher}-*/report.json; do
    jq -r '[.task, .status, .n, (.accuracy // .student_accuracy), (.teacher_accuracy // "-")] | @tsv' "$report"
done

printf '=== GPU ===\n'
if command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv; then
    :
else
    printf 'GPU metrics unavailable.\n'
fi

printf '=== LAUNCHER ===\n'
if [[ -f "$launcher_log" ]]; then
    tail -n 10 -- "$launcher_log"
else
    printf 'Waiting for launcher log at %s.\n' "$launcher_log"
fi
