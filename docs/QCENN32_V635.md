# V6.3.5 — long-context, fixed-width quantum streaming

This is a new trainable byte-level model, not a Qwen conversion. All
input bytes (2..4096 UTF-8 bytes) are bound sequentially into a persistent
memory register; no silent suffix truncation. A cyclic local uniformly
controlled RY update consumes one byte at a time. Two recent bytes
condition a learned nibble/tree readout; the latent state provides
additional conditioning. All weights are trained by a classical optimizer.

With eight memory qubits and three eight-qubit output registers the
maximum is 32 logical qubits. Strict mode emits at most three bytes,
with terminal-only measurement. Streaming mode measures each output byte,
keeps the previous two measured registers as controls, and resets only
the oldest output register before reuse. No memory reset/measurement,
classically conditioned gates, or classical learned fallback. Classical
measurement records can grow with output length. Measurement backaction
changes the memory state; streaming is not fully unmeasured coherence.

The fast GPU simulation samples the exact conditional quantum instrument
(one retained memory amplitude vector per trajectory). Commuting output
bit measurements can be sampled sequentially without changing the
joint byte distribution. This is a simulator, not a physical QPU.
Independent Aer MPS verification uses actual RY/CX/measure/reset circuits
on shorter prefixes/outputs and a separate dense Aer 16-qubit circuit
with the full prefix and one output byte. Coarse output-position and
adjacent-pair projections check later streaming behavior. The CLI can build long circuits with an
explicit gate budget; actual long Aer runtime is not guaranteed.

Default study: 18 training trials, 2 seeds, contexts 32/128/512/4096,
quantum and parameter-matched classical, no-entanglement controls at
the longest context. Up to 1024 steps, batch 128 (32 for >=1024 context);
16 teacher-forced target bytes per window. Default compute cap is
524,288 context-length times optimizer steps per trial (128 steps at
4096 context). Quantum/classical peers have identical budgets; different
context lengths have unequal optimization budgets. Disable the cap with
--max-encoding-steps 0 for equal step counts. Long training is much
more expensive than short contexts. Set --steps 128 for an initial
pilot or --contexts 32 128 512 for a cheaper training sweep; inference
and extrapolation still consume all 4096 bytes. No guarantee of
retaining all input information. The memory probes compare first-byte
NLL, TV versus the eight-byte suffix, and sensitivity to reversing the
earlier prefix. Sensitivity alone is not semantic retrieval or reasoning.

Pinned WikiText-2 splits are concatenated independently, with newline
separators; target spans do not overlap, prefixes may. Previously used
official test split is a development comparison, not a fresh holdout.
Compare n-grams, matched classical and training seeds. GPU workers score
held-out windows and generate 512-byte trajectories from 4096-byte
prefixes; Aer workers independently verify short strict and streaming
circuits and full-prefix one-output circuits. Report raw output bytes and UTF-8 validity; lossless byte
vocabulary does not imply valid UTF-8 or useful prose.

Run only after V6.3.4 finishes; shared GPU lease and occupancy preflight
prevent overlapping experiments. Eight GPU slots and 320 allocated CPU
threads; telemetry saved, actual saturation not promised.

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pytest -q tests/test_qcenn32_v635.py
    mkdir -p logs
    nohup "$PY" -u experiments/launch_qcenn32_v635.py \
      --gpus 8 --cpus 320 --root results/qcenn32-v635-full \
      > logs/v635-full.log 2>&1 < /dev/null &
    echo $! > logs/v635-full.pid
    disown

Final report: results/qcenn32-v635-full/final/report.json.
Long trajectory generation after training:

    "$PY" scripts/run_qcenn32_v635.py infer --run results/qcenn32-v635-full \
      --prompt "The history of Vienna begins" --generate-bytes 512 \
      --engine trajectory --device cuda:0 --output-dir results/v635-demo

Actual strict three-byte circuit:

    "$PY" scripts/run_qcenn32_v635.py infer --run results/qcenn32-v635-full \
      --prompt "The history of Vienna begins" --generate-bytes 3 \
      --mode strict --engine aer --shots 8 --output-dir results/v635-strict

See LICENSE and CITATION.cff. No physical quantum advantage, quantum
optimizer, full pretrained model, or long-context reasoning claim.

## Full-prompt FastEval-50

    "$PY" scripts/fast_eval_qcenn32_v635.py \
      --run results/qcenn32-v635-full \
      --questions results/qcenn32-v622-full/benchmark-data/questions.json \
      --device cuda:0 --output-dir results/qcenn32-v635-fast50

All prompt bytes are encoded. Overlength inputs abstain, rather than
truncate. Question-blind and reversed-byte controls preserve input length,
options and suffix. Report coverage, accuracy and context hashes separately
for frozen quantum/classical models. This is constrained byte-letter
ranking with no chat instruction tuning or physical benchmark circuits.
