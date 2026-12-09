# V6.3.3 — lossless byte-level coherent recurrent model

V6.3.2 collapsed greedy outputs into OTHER (about half of targets) and
serial CPU Aer evaluation left the other GPUs idle. V6.3.3 removes OTHER
entirely: 256 raw UTF-8 byte values, eight-byte context, two generated
bytes, and six/eight latent qubits (22/24 logical qubits). A byte prefix
is classical input binding into learned rotation tables, not a stored
16/64-bit quantum input register. The output registers coherently control
later gates, with no mid-circuit measurement, reset or classical fallback.
The learned binary readout tree, low/high-nibble transition rotations,
and retained latent state improve expressiveness by construction, but
predictive improvement is a testable hypothesis, not a promise.
The recurrent state is unitary; no claim that it can learn dissipation
or arbitrary context forgetting. Output bytes are not guaranteed valid
UTF-8 in isolation. No Qwen checkpoint or V6.2.2 token-distillation claim.

## Research basis
- Xue et al., ByT5, TACL 2022, https://doi.org/10.1162/tacl_a_00461:
  lossless byte representations.
- Möttönen et al., https://arxiv.org/abs/quant-ph/0407010:
  uniformly controlled rotation synthesis with Gray code.
- Göğüş et al., https://arxiv.org/abs/2610.12806:
  capacity limits of unitary recurrent byte modeling and the importance of
  strong short-context controls. We retain unitary dynamics to respect
  the terminal-only contract, not their dissipative architecture.
- Aer method support: https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html.
  MPS is CPU-only. At 22/24 qubits the independent Aer verifier defaults to CPU dense statevector (bounded to 2 GiB per worker) so terminal shots need not re-collapse an MPS repeatedly; --aer-method matrix_product_state is available. GPU path is our own exact differentiable real-amplitude
  contraction of the explicit circuit. It sums all unnormalized first-byte
  branches into a joint two-byte terminal distribution before one joint
  multinomial draw; never substitutes a classical LM or samples an
  intermediate model state. Actual Aer counts are independently recorded and compared against the compact GPU Born projections only at aggregation, avoiding redundant CPU full-joint contractions.

## Study
Pinned WikiText-2 raw train/validation/test, nonoverlapping windows within
original rows, byte-level NLL/BPB/accuracy and separate sampled statistics.
65,536 training, 4,096 validation, 8,192 held-out windows by default.
Four primary quantum configurations and four equally budgeted
parameter-matched classical configurations, two seeds each, plus four
quantum controls (short context and no entanglers for each memory width).
Twenty default trials, dynamically dispatched to free GPU slots. Select
configuration by mean validation NLL across seeds, then best seed.
Classical configuration independently selected on validation among the
same width. Evaluate both seeds of each selected configuration and the
matched-width controls. Paired held-out window bootstrap intervals for
NLL differences are descriptive, not a population-wide proof. Unigram, smoothed bigram, trigram from
training targets only. Quality gates include beating all three n-grams
and the classical control, avoiding majority/repetition collapse and
sampling agreement. A failure is an informative result, not a passing
model. No physical QPU, quantum training or quantum advantage claim.

## Resource allocation on QLM2
Exclusive allocation of eight GPUs and 320 CPU threads required. Do not
launch on the currently running V6.3.2 job's GPU. Launcher checks GPU
UUIDs, existing compute processes and CPU affinity, and takes advisory
GPU locks to prevent overlapping V6.3.3 invocations. Independent training
processes each use one GPU and 40 disjoint CPU threads; GPU slots are
refilled dynamically. Final stage runs eight GPU exact-score/batched
terminal sampling shards (four contexts per contraction batch) with 4
CPU threads each, plus 256 CPU-only Aer shards sharing the other 288
threads (one or two threads each by default). CPU partition
does not guarantee saturation; actual utilization depends on kernel
size, memory bandwidth, I/O and available scheduler allocation. Stages
have different resource requirements. No installation of a GPU Aer wheel.
Resource telemetry (five-second sampling of allocated CPU and GPU utilization) is recorded in resource-telemetry.jsonl. All reports, selected angle hashes, per-example predictions, raw sampled
counts and representative QPY files are retained. The final aggregator
rejects missing/duplicate test or measurement shards.

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pytest -q tests/test_qcenn32_v633.py
    mkdir -p logs
    nohup "$PY" -u experiments/launch_qcenn32_v633.py \
      --gpus 8 --cpus 320 --root results/qcenn32-v633-full \
      > logs/v633-full.log 2>&1 < /dev/null &
    echo $! > logs/v633-full.pid
    disown

Use fresh output root. Observe logs/v633-full.log, q*.log, gpu-eval-*.log
and aer-eval-*.log. Final report is results/qcenn32-v633-full/final/report.json.
Synthetic CI verifies exact statevector and actual Aer equivalence, gradients,
parameter-matched controls and sharded aggregation. It is not real corpus
performance. Full-width GPU runtime and real data quality require QLM2.
