# QCeNN-QDiffusion V8.4: hierarchical vocabulary and training-only distillation

Research branch: research/v840-quantum-diffusion. V8.3 is preserved unchanged.
The motivating LRZ V8.2 results show 25-qubit measured-circuit execution and
poor open-ended generations (e.g. "intelligence intelligence?"). The
composition-only model has not learned factual sentence generation. V8.3
completed on LRZ, but its final accuracy was not supplied with the log.
V8.3 documentation reports a local answer-tokenization-sensitive composition
improvement. Do not equate that pilot with LLM knowledge.

## Architecture

V8.4 retains the position-specific token-local input rotations of V8.3.
Four direct rotation banks are coherently selected by two memory bits.
Trainable controlled RY interactions are inserted into the memory layers.
The vocabulary register is 16 wires; 4 memory wires yield 20 logical qubits
(22/24 with 6/8 memory). A fixed bijective vocabulary codebook reorganizes
the 49152 valid codes using a balanced random-projection tree of frozen
SmolLM2 input embeddings. Similar embeddings may share code prefixes;
semantic organization is a hypothesis, not a measured result. The native
token-ID codebook is the exact matched control. The prefix 11 is excluded
by circuit controls, and terminal code measurements are decoded through
the static permutation. The host does not rank or predict tokens in the
measured path. No teacher, classical attention, neural denoiser or
classical LM head at inference. The independent denoising-position
circuits use classical mask scheduling and token feedback, not a single
coherent full-sentence circuit. Simulation and AdamW are classical.

## Training-only teacher

The optional teacher is the pinned SmolLM2-135M-Instruct, verified against
the source weight hash in the data cache. It provides top-K probability
targets on a fixed train-only subset of causal contexts. The causal
teacher never sees future answer tokens or validation/test prompts.
The top-K probabilities retain their original mass, with a grouped
other-token bin. This is cross entropy on a coarsened distribution, not
full-vocabulary KL or a bidirectional teacher. Both AR and diffusion use
the same cached teacher supervision and equal hard/soft batch budgets.
Teacher preparation uses one leased GPU, then eight students train in
parallel. Teacher weights are not exported with the student.
The diffusion objective can replace 5% of visible answer tokens during
training (never the target or prompt), making refinement less dependent
on entirely correct revealed tokens. Set --visible-noise 0 to ablate.
This remains a conditional block-masked denoising objective, not a full
diffusion ELBO. Primary heldout uses random reveal without refinement
for equal call counts; sentence probes optionally refine, with cost
recorded. The objective includes causal KD for both arms.

## LRZ: first real instruction run

The comparison uses four memory qubits, native vs embedding-derived
codebook, AR vs diffusion, two seeds (eight independent GPU workers).
The existing GPU lease system respects CPU affinity and rejects busy
GPUs. The default 128/192-token context may truncate long questions;
FastEval reports truncation. For longer prompts consider a separate
larger-context run; do not silently change the matched baseline.

```bash
git fetch origin
git switch --track origin/research/v840-quantum-diffusion
export PY=.venv-qcenn/bin/python
export PYTHONPATH=src:scripts:examples
OMP_NUM_THREADS=4 "$PY" -m pytest -q tests/test_qcenn_v840.py
mkdir -p logs
export V840_CACHE=results/v840-dolly-cache
export V840_RUN=results/v840-dolly
bash scripts/v840.sh prepare --examples 8192 --validation 256 --test-examples 256 \
  --context 192 --block 8 --max-answer 192 --answer-space
nohup bash scripts/v840.sh compare --gpus 8 --cpus 320 --memory 4 \
  --codebooks native semantic --seeds 840 841 --route-bits 2 --layers 6 \
  --controls 4 --steps 4096 --batch 64 --kd-weight .35 --kd-batch 32 \
  --kd-targets 65536 --kd-topk 16 --teacher-batch 64 --lr .003 \
  --eval-interval 256 --validation-targets 1024 --test-generations 32 \
  --new-tokens 64 --rounds 4 --refine 1 --limit 50 \
  --timeout 14400 --total-timeout 43200 --verify-timeout 1800 \
  > logs/v840-dolly.log 2>&1 &
```

All seven FastEval tasks, held-out instruction generation, ten sentence
probes in both beam and exact Born-sampled modes, and sampled full-circuit
verification run automatically unless explicitly skipped. No exact-match
gate is appropriate for general Dolly responses. A short exact-match
composition pilot is available via prepare-composition with new paths,
--kd-weight 0 --test-generations 32 --min-heldout-exact .75 --skip-fast.
Because the composition split was used for earlier versions, this is a
regression test rather than a fresh confirmation set.
Dolly and public benchmarks may overlap with teacher pretraining; no
contamination-free benchmark claim is made. Probe metrics (length,
repeated trigrams, novelty and sentence-like punctuation) are surface
diagnostics and not correctness. Inspect actual generated answers.

```bash
tail -f logs/v840-dolly.log
jq '{status,stages,failures,teacher}' results/v840-dolly/pipeline-report.json
jq -r '.selected[]' results/v840-dolly/selection.json
jq -r '.trials | to_entries[] | [.key,.value.sentences_beam.sentence_like,.value.sentences_sample.sentence_like] | @tsv' results/v840-dolly/report.json
jq -r '.trials | to_entries[] | .key as $name | .value.tasks | to_entries[] | [$name,.key,(.value.accuracy*100),(.value.denoise_accuracy*100),(.value.blind_accuracy*100)] | @tsv' results/v840-dolly/report.json
```

The report and selection reside in the parent directory. Generation,
verification and repeat evaluations need a selected child checkpoint.

```bash
export V840_RUN="results/v840-dolly/$(jq -r '.selected[] | select(startswith("diffusion-q4-semantic-"))' results/v840-dolly/selection.json)"
bash scripts/v840.sh sentences --engine beam --new-tokens 64 --threads 16
bash scripts/v840.sh generate --engine sample --prompt 'What is artificial intelligence?' --new-tokens 64
bash scripts/v840.sh verify --shots 1024 --threads 32
```

If training benefits from the new representation, scale8 can reuse the
same teacher cache with --teacher-cache results/v840-dolly/teacher and a
fresh V840_RUN, global batch 8 times the device batch. No resource use,
quality, or speed guarantee until measured. Do not run competing
launchers on the same allocated GPUs. Native Aer/CI/LRZ execution is
pending until tests run. No physical QPU or quantum advantage claim.
