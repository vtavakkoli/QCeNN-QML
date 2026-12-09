# V6.3.2: coherent recurrent quantum student (not exact Qwen conversion)

V6.3.1's three-bit four-token slice generated only repeated pairs, even though
its reversible circuit was correct. V6.3.2 instead learns a bounded-width
unitary autoregressive student. With six-bit tokens, two prefix and two
output tokens plus six latent qubits, the entire circuit has 30 logical
qubits. Rotations conditioned on prefix, latent and preceding output bits,
with local recurrent entangling updates, generate output directly from
terminal counts. All controlled RY gates are explicitly lowered to RY/CX/RY/CX, compatible with Aer MPS. The latent register is intentionally entangled and traced
out at readout: it is not scratch space asserted to be clean.

Training uses classical AdamW with exact differentiable contraction of
teacher-forced branches. Optional V6.2.2 distillation uses the verified
full-width emulated checkpoint OFFLINE on training examples only. Neither
teacher nor classical conditional probability scoring participates in the
measured circuit forward. No claim of physical quantum training, QPU
execution, full Qwen equivalence or quantum advantage.

The training-only top 63 Qwen tokenizer IDs plus OTHER form 64 buckets.
OTHER is not a valid token or a recoverable original word. Report bucket
NLL/perplexity, per-position accuracy, known-token metrics, coverage,
unigram/bigram/trigram training-only baselines, actual measured sample
diversity/repetition, conditional shot coverage and timing. Exact diagnostic
probabilities and smoothed measured NLL are separate. Do not compare bucket
perplexity with full-vocabulary V6.2.2 PPL 88.21. Output diversity alone is
not quality: a uniform random circuit can be diverse. Gate requires
held-out improvement over unigram for both all buckets and conditional known tokens, and measured diversity/coverage/repetition.
The much stronger trigram and offline teacher are reported, not silently
used as model fallback. Quality failure is a valid result.

## Real experiment
Use pinned WikiText-2 official train/validation/test splits. Vocabulary
built only on train; disjoint nonoverlapping windows within corpus rows.
Validation selects the angle checkpoint and trial by validation gates, then bucket NLL + 0.25 conditional known-token NLL; test is evaluated once. Training adds a conditional known-token loss (default weight 0.5) to prevent the OTHER bucket from dominating the objective.
Previous research used the same official test split, so it is held out
from this training, not globally untouched.

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pytest -q tests/test_qcenn32_v632.py
    "$PY" experiments/run_qcenn32_v632.py prepare \
      --parent results/qcenn32-v622-full --teacher-examples 512 \
      --output-dir results/qcenn32-v632-data
    "$PY" experiments/run_qcenn32_v632.py train \
      --data results/qcenn32-v632-data --device cuda:0 \
      --output-dir results/qcenn32-v632-trial0
    "$PY" experiments/run_qcenn32_v632.py test \
      --data results/qcenn32-v632-data --trials results/qcenn32-v632-trial0 \
      --aer-examples 64 --shots 2048 --teacher-test-examples 128 \
      --output-dir results/qcenn32-v632-final

The user can run independent training trials on separate allocated GPUs,
then pass every completed trial path to --trials. No training on test.
Archive data.json, teacher-train.npz, trial reports and angles, selected
angles, final report, measured-counts.jsonl and representative.qpy.
Only real experiment results may establish model quality. Synthetic smoke
data is labeled and cannot qualify the scientific gate.

## Detached multi-GPU run (allocated devices only)

    mkdir -p logs
    nohup bash experiments/launch_qcenn32_v632.sh > logs/v632-full.log 2>&1 < /dev/null &
    echo $! > logs/v632-full.pid
    disown

The launcher verifies GPU visibility and CPU affinity, prepares one training-only teacher bank, runs up to eight independent training trials (one per GPU) and evaluates the validation-selected winner once. It fails closed if any trial fails. The root must be fresh. Environment GPUS, THREADS, STEPS, TEACHER_EXAMPLES, AER_EXAMPLES, SHOTS, TEACHER_TEST_EXAMPLES can override the default allocated-run budgets before launch; these choices must be fixed before test.
