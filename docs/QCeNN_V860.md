# QCeNN-QDiffusion V8.6 — recurrent cellular memory

Branch: research/v860-quantum-diffusion, descended from V8.5. V8.4 and V8.5
remain separate reproducible baselines. V8.4 LRZ output was incoherent
in both beam and actual Aer generation. Question-conditioned accuracy
was near the question-blind control. V8.5 documentation reports strong
copy/reverse results on a repeated template, but changed wording reduced
accuracy. The V8.6 primary target is general instruction and sentence
generation, not another small composition-only training run.

## Quantum architecture

The prompt and noisy answer are partitioned into chunks (default 16
tokens). Token-local frozen embeddings are projected to RY gate angles.
Only commuting contributions *within one chunk* are added on the host.
Successive chunks are re-uploaded into the same coherent memory register;
no state reset occurs between chunks. Memory consists of 4-wire cells
with local and cross-cell CX edges. Trainable controlled RY interactions
and core rotations follow the upload passes. Optional second pass visits
chunks in reverse order. Widths 4/8/12 give 20/24/28 logical qubits with
the 16-wire native SmolLM2 vocabulary register (49152 valid token IDs).
Four memory wires distributed across cells condition four readout banks
and learned single/pair basis features. The simulator marginalizes the
remaining memory wires exactly. This reduces gradient cost but also
restricts output access to those four wires; larger memory does not
guarantee more expressive output.

An optional recent-token gate-angle residual retains some direct
conditioning from V8.4. It does not replace the recurrent circuit;
however, the learned distribution might ignore memory. Use --no-direct
to test a memory-only model. There is no learned classical contextual
network, classical neural head, teacher or retrieval at inference.
Native token IDs are measured directly; prefix 11 is excluded.
One coherent circuit per denoised position, not a single coherent
whole-answer circuit. Training and exact contractions are classical
simulation, as is Aer. No physical QPU or quantum advantage claim.

## Learning

The default weighted loss uses hard-token NLL (.40), causal teacher
distillation (.35), complete answer-block causal factorization (.20),
and prompt contrast (.05). The block term is a sum of causal conditional
log probabilities, normalized by token count, not a joint quantum
sentence circuit or diffusion ELBO. Contrast compares the same fully
masked first answer block under its actual prompt and a different
training prompt, using a mean-token margin. This is noisy supervision:
different prompts can admit similar answers. It is an optional low-weight
heuristic, not a guarantee of semantic reasoning. Both AR and diffusion
receive the same auxiliary objectives. Diffusion also receives visible
token corruption and sampled model roll-in after warmup: one visible
answer slot can be replaced by a model-generated token while keeping
the supervised target masked. No gradients through sampling.

V8.4 cache and teacher manifests are supported, with identity checks.
New teacher cache uses the pinned SmolLM2 checkpoint and top32
probabilities (up to 64), with absolute mass plus grouped other bin.
The teacher only observes causal train contexts; no validation/test
teacher outputs enter training. Teacher target count and actual retained
mass are reported. Checkpoint and seed selection use fixed validation
.50 causal + .25 denoising + .25 fully masked NLL. All heldout and
benchmark evaluations use frozen checkpoints.

## LRZ

Use your existing V8.4 Dolly cache if it is complete and has the intended
split/context. Otherwise prepare a new cache with --examples 8192
--validation 256 --test-examples 256 --context 128 --block 8
--max-answer 192 --answer-space. Do not mix reports from different
caches as matched comparisons. Use fresh output paths.

```bash
git fetch origin
git switch --track origin/research/v860-quantum-diffusion
export PY=.venv-qcenn/bin/python
export PYTHONPATH=src:scripts:examples
OMP_NUM_THREADS=2 "$PY" -m pytest -q tests/test_qcenn_v860.py
mkdir -p logs
export V860_CACHE=results/v840-dolly-cache
export V860_RUN=results/v860-dolly
nohup bash scripts/v860.sh compare --gpus 8 --cpus 320 \
 --memory 4 8 --seeds 860 861 --layers 2 --chunk 16 --passes 1 \
 --controls 3 --steps 2048 --batch 32 --kd-weight .35 --kd-batch 16 \
 --kd-targets 65536 --kd-topk 32 --teacher-batch 64 \
 --seq-weight .2 --seq-blocks 2 --contrast-weight .05 --contrast-blocks 1 \
 --rollin-rate .25 --rollin-warmup 256 --lr .003 --eval-interval 256 \
 --validation-targets 1024 --test-generations 32 --new-tokens 64 \
 --rounds 4 --refine 1 --limit 50 --timeout 14400 --total-timeout 43200 \
 --verify-timeout 1800 > logs/v860-dolly.log 2>&1 &
```

The eight GPUs train two objectives x two widths x two seeds after
a shared teacher preparation phase. Full sentence probes (beam and
Born), heldout generation, and all seven FastEval-50 tasks are run
automatically. FastEval reports correct-question, denoising,
question-blind and shuffled-question accuracy (same answer choices,
different question). A shuffle is a diagnostic rather than a new
labeled benchmark. Prefix truncation is reported. Causal perplexity
and fully masked NLL are distinct; masked NLL is not AR perplexity.
Surface-form sentence scores are not semantic correctness. Inspect
the actual text. No open-ended exact-match quality gate is applied.

For the next matched-width run, after the first pipeline releases its
GPU leases, set a new run path and use --memory 8 12 --batch 16
--kd-batch 8 --seq-blocks 1 --chunk 32. Reuse the teacher cache via
--teacher-cache results/v860-dolly/teacher. Set --steps 2048 or a
smaller pilot budget. All widths in that run use the same batch
configuration. The 12-memory-qubit model has substantially higher
simulation cost; no throughput promise. The default verifier executes
up to 24 logical qubits and exports QPY only for larger circuits.
--verify-max-qubits 28 opts in to expensive 28-qubit simulation;
--verify-method matrix_product_state selects exact-truncation CPU MPS
(no claim that it will be faster). EXPORTED_ONLY is not verification.
The worker supports --aer-device GPU for statevector if installed.

```bash
ROOT=results/v860-dolly
jq '{status,stages,failures}' "$ROOT/pipeline-report.json"
jq -r '.trials | to_entries[] | [.key,.value.heldout.metrics.ar_nll,.value.heldout.metrics.full_mask_nll,.value.fast_summary.accuracy,.value.fast_summary.blind_accuracy,.value.fast_summary.shuffled_accuracy] | @tsv' "$ROOT/report.json"
export V860_RUN="$ROOT/$(jq -er '.selected[] | select(startswith("diffusion-q8-"))' "$ROOT/selection.json")"
bash scripts/v860.sh generate --engine beam --device cpu --threads 16 --prompt 'What is artificial intelligence?' --new-tokens 64 --refine 1
bash scripts/v860.sh sentences --engine sample --new-tokens 64
bash scripts/v860.sh verify --shots 1024 --threads 32
```

The model, worker, orchestration, and regression tests are implementation
artifacts, not measured LRZ performance. Local connector commits cannot
execute the LRZ job. Qiskit/Aer regression and full-width circuit results
must be obtained before claiming circuit agreement. Native GPU timing,
language quality and generalization are pending.
