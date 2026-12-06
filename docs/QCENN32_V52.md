# V5.2 shot-aware fine-tuning

Training starts from pinned V3 and updates existing adapters in selected
DeltaNet layers. Backbone and calibration are frozen. The teacher is a
separate frozen V3 bank. Selected heads receive ideal binomial samples
matching V5.1 normalized signed-overlap statistics, with a straight-
through affine gradient; other heads are clean. This is classical
surrogate fine-tuning, not quantum circuit training.

The objective combines next-token NLL, teacher KL, teacher-top1 margin
loss and parameter regularization. Clean, exact-dual, target-shot and
stress-shot validation use fixed separate seeds. Checkpoint selection
uses validation only with clean-preservation gates, including the
unmodified checkpoint as a possible winner. The official WikiText test
split is not used for optimization or selection; prior project runs have
used that corpus. Test results are exploratory, not a fresh external
benchmark. Dolly train/validation use normalized prompt hash splits.

Start with layer 0/head 0 at the measured 65,536-shot target:

    "$PY" -m pytest -q tests/test_qcenn32_v52.py
    "$PY" -u scripts/train_qcenn32_v52.py \
      --v3-dir ../QCeNN-QML/results/qcenn24-qmemory-v3 \
      --layers 0 --heads 0 --steps 1000 --seq-len 64 \
      --shots 65536 --stress-shots 4096 \
      --output-dir results/qcenn32-v52-train

Then run actual circuits with --candidate-dir results/qcenn32-v52-train/final
using scripts/run_qcenn32_v51.py, --columns all --prefixes all --inject
and the same token IDs, shot count and seed as baseline. The runner also
reports exact-dual full-head injection, token margins and teacher
agreement. For actual held-out circuit inference use additional token
sequences not used in training. No fully coherent model or quantum
speedup claim. A training checkpoint is not automatically a measured
quality pass.
