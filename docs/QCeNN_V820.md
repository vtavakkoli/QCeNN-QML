# QCeNN-QDiffusion V8.2: quantum pointer-generator

V8.1 pilot (reported LRZ results): validation-selected q4 diffusion 4/8
exact held-out ordered pairs, both AR controls 1/8, q8 diffusion 0/8.
All four held-out denoising NLL differences favored diffusion. Small
diagnostic test only; no confirmed language capability. V8.2 adds a
general quantum copy path rather than merely increasing memory width.

## Model boundary

V8.1's exact input encoding, quantum memory and generative branch are
retained. A pointer register selects one of the most recent 15 input
positions (default 4 pointer bits), or code zero for generation. The
selector is built by trainable RY gates conditioned on the quantum memory,
previous selector bits and target position. A reversible flag controls
every gate of the existing generative readout. For nonzero selector
outcomes, reversible gates load the corresponding public input token
constant into the 16-bit vocabulary register. The flag is uncomputed.
Only the vocabulary register is measured. Orthogonal pointer outcomes
yield a normalized marginal distribution; repeated source IDs add
probability, not amplitude. No classical retrieval, alignment classifier,
answer fallback or token selection is used by measured inference.
Short histories duplicate the most recent valid token for padded source
slots; all candidates are fixed by input position, not lexical ranking.
The input includes chat formatting and can contain EOS. The model learns
whether to copy these tokens. It is not a hard-coded task solver.

Default 4 memory + 4 selector + 1 flag + 16 output = 25 logical qubits.
Use 3 memory for 24 qubits or pointer-bits 0 for the 20-qubit V8.1 control.
The pointer adds parameters and circuit width; no equal-compute claim.
All exact training and likelihood calculations are classical simulation
of the circuit; beam and confidence scheduling are classical diagnostics.
One coherent circuit per denoised position, not a whole-answer circuit.
No QPU or quantum advantage claim.

## Controlled comparison

Fresh 16-word composition dataset: 256 prompts with both ordered and
reversed instructions. Unordered pair groups are assigned to a single
partition, including both orientations. 192 training, 32 validation,
32 test prompts. This replaces the repeatedly inspected V8.1 eight-pair
test for model development. V8.1 cache can also be reused as a regression
test, not independent confirmation. Same lexical words occur across
splits; the task is compositional copying, not unseen factual knowledge.

Eight GPU jobs: AR/diffusion x pointer off/on x two seeds at 4 memory
qubits. Same base architecture and optimization budget. Same fixed
validation split/noise, validation-based checkpoint and seed selection,
frozen held-out evaluation. Pointer-vs-no-pointer and diffusion-vs-AR
comparisons for matched seeds. Exact-text+EOS and exact-token+EOS metrics,
copyable vs noncopyable NLL, order/reverse breakdown, optional exact Born
samples and all seven FastEval tasks with blind controls.
Confidence reveal is an optional beam-only diagnostic; it requires more
circuit probability evaluations than random reveal. The primary comparison
defaults to random reveal and no refinement, as in V8.1. The 75% composition
gate requires exact token sequence plus EOS (stricter than decoded text),
and applies only to selected pointer diffusion candidates, not open chat.

## LRZ

```bash
git pull --ff-only origin main
export PY=.venv-qcenn/bin/python
export PYTHONPATH=src:scripts:examples
OMP_NUM_THREADS=4 "$PY" -m pytest -q tests/test_qcenn_v820.py
mkdir -p logs
export V820_CACHE=results/v820-composition-cache
export V820_RUN=results/v820-composition
bash scripts/v820.sh prepare-composition
nohup bash scripts/v820.sh compare --gpus 8 --cpus 320 --memory 4 \
 --pointer-bits 0 4 --seeds 820 821 --steps 2048 --batch 32 \
 --layers 6 --passes 2 --eval-interval 128 --new-tokens 12 \
 --test-generations 32 --sample-generations 32 --min-heldout-exact .75 \
 --skip-fast --skip-verify > logs/v820-composition.log 2>&1 &
```

A fresh cache directory is required. Existing cache can be reused without
preparing again. Check available allocation before launch.
For the old split regression set V820_CACHE=results/v810-pairs-cache,
V820_RUN=results/v820-pairs-regression; use --test-generations 8.
After a promising pilot, create a separate Dolly cache (8192 train, 256
validation, 256 test) with context 128, block 8 and max answer 128.
Use the same comparison grid; do not use exact-text quality gate for
open-ended chat. DDP single-arm mode is available via scale8.

```bash
jq '{status,heldout_exact_gate,paired_objective_comparisons}' results/v820-composition/report.json
export V820_RUN="results/v820-composition/$(jq -r '.selected[] | select(startswith("diffusion-q4-p4-"))' results/v820-composition/selection.json)"
bash scripts/v820.sh generate --engine beam --schedule confidence --refine 2 --prompt 'Repeat these two words in reverse order: duck tiger' --new-tokens 12
bash scripts/v820.sh verify --shots 1024 --threads 32
```

Verification exports QPY before simulation, logs stages, supports CPU
statevector, optional CPU MPS and GPU-enabled Aer with no silent fallback.
Full-width 25-qubit circuit can be costly because of controlled generation
gates. Use an allocated free GPU or CPU threads. Small-circuit exhaustive
parity and terminal measurement tests are included, but native Qiskit/Aer
and LRZ training results are pending until tests actually execute.

Forced-selector tests additionally check all four routes on a small
vocabulary, including exact copying of a token from the input without
depending on its trained generation likelihood. These are circuit
correctness tests, not learned language quality results.
