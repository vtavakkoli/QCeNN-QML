# V6.3 — task-oriented NLL optimization

Eight matched objective profiles warm-start from the verified V6.2.2 selected checkpoint (default), or V6.2.1 when explicitly selected. The immutable data/configuration contract and original frozen Qwen backbone are still pinned to the verified V6.1 lineage.
A: KL 1, hidden 1, NLL 0.1 (original objective);
B: 0.5, 0.5, 1; C: 0.1, 0.1, 1; D: 0, 0, 1 (independent);
E: 1, 0, 1; F: 0, 0.1, 1; G: 0.01, 0.01, 1; H: 0.1, 0, 2.
All use the same seed, data, frozen backbone and default cosine LR
0.0005 to 0.000005 over 256 attempted steps. Guarded rollback halves
effective LR and restores best parameters, resets AdamW moments. Four
rollbacks end a trial. Nominal LR endpoints may differ from actual updates.

Validation selects only the lowest average clean/noisy ground-truth
next-token NLL. Perplexity = exp(NLL) for each mode; teacher top-1 is
diagnostic only. No test or MC question is used for training or selection.
Validation uses the same pinned 16 windows as V6.1, 496 predictions each mode.
Native validation NLL and argmax IDs are computed once per trial, not at
every checkpoint. D never runs a teacher forward during training. E/H omit
hidden hooks; all validation omits hidden capture and teacher KL calculation.
No approximate top-k softmax or altered integer arithmetic. The training
budget is halved relative to V6.2.1; measure runtime before claiming speedup.

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pytest -q tests/test_qcenn32_v63.py tests/test_qcenn32_v63_warmstart.py
    mkdir -p logs
    nohup "$PY" -u experiments/run_qcenn32_v63.py \
      --legacy-nll --parent results/qcenn32-v622-full \
      --root results/qcenn32-v63-full \
      --gpus 0,1,2,3,4,5,6,7 --cpus 320 \
      --steps 256 --eval-interval 32 \
      --lr-start 0.0005 --lr-end-ratio 0.01 \
      > logs/v63-full.log 2>&1 &

Use only idle allocated devices. If fewer GPUs are available specify a
matching subset of profiles, e.g. --profiles B,D with two GPUs and a
matching CPU budget. Preserve V6.2.1; do not interrupt it implicitly.
After selection, compare the selected V6.2.x parent and V6.3 against native
NLL/perplexity on the same 32 test windows used by V6.1 (992 predictions per mode; reused test
protocol, not a new untouched test). Functional NLL gate: clean AND noisy
delta NLL <= 0.05, >=100 predictions each. This is a pilot NLL criterion,
not full functional equivalence or a statistically established noninferiority
claim. Teacher reconstruction gates are not evaluated. Five real MC tasks,
50 questions each, native/selected-parent/V6.3 using the same fast shuffled
label score. The final test reports both native-relative NLL and V6.3-minus-
parent NLL; test data never selects a checkpoint.
All results are classical QAT/emulation, no measured circuit claim.
Output pipeline-report.json, selected checkpoint, individual reports.


If V6.2.2 has not completed or its pipeline is PARTIAL, explicitly use
`--parent results/qcenn32-v621-full`. The orchestrator and runner verify the
selected candidate SHA256 and the full V6.1 lineage before training. V6.3
starts from that selected candidate's weights, not a fresh V6.1 initialization.
The final report records whether V6.3 improved both clean and noisy NLL over
its chosen parent; teacher agreement remains diagnostic, not a training gate.
