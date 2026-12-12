# QCeNN V8.9 quality-first hybrid

V8.7 documented controlled-sentence results and 0/64 exact on external open QA.
V8.9 temporarily relaxes the fully quantum inference constraint to preserve
pretrained language generation. It is an autoregressive hybrid, not a fully
quantum diffusion model. The V8.7 branch remains unchanged. No claim is made
that V8.9 learns full language capabilities from quantum circuits alone.

## Architecture and training

Load the pinned SmolLM2-135M-Instruct pretrained decoder and verify the
weight SHA against the existing V8.4 cache. Freeze all original weights.
By default select two internal MLP layers at one-third and two-thirds of
the decoder depth. For each, substitute a fixed fraction alpha of its
original output with a trainable quantum branch:

    output = (1-alpha) * original_MLP(x) + alpha * quantum_branch(x)

The branch has classical input projection, 4 or 6 logical qubits with
two RY/CX rounds, exact Z and neighboring ZZ expectations, and a classical
output projection. This is partial *output* substitution: the original
MLP still executes for alpha<1, so alpha is not a FLOP reduction or a percentage of
the entire model converted. Attention, embeddings, normalization and
the LM head remain classical. Circuit widths are per internal branch
invocation, not a coherent end-to-end register. Exact inference uses
classical differentiable statevector contraction. Optional Aer generation
uses measured expectations for each invocation, with finite-shot noise.
There is no physical QPU, no hidden fallback, and no quantum speedup claim.

The loss combines 30% supervised CE, 50% full-vocabulary KL to the
untouched pretrained model on identical causal contexts, and 20%
normalized MLP reconstruction error. The teacher is the same frozen
backbone with replacement disabled, not a second pretrained checkpoint.
Train using the existing Dolly cache's train blocks; validation selects
the model before heldout and FastEval are opened. Exact causal contexts
use the rolling history stored in that cache. Prompt positions are not
supervised by CE. The independently trained classical branch has the
same trainable parameter count and projection dimensions, but replaces
quantum rotations with a tanh recurrence. All experiments use the same
alpha. A separate removed-branch intervention leaves the original
MLP attenuated, but omits the learned branch; the untouched base restores
the original MLP output. This tests whether the trained branch contributes
beyond merely keeping the backbone. It is not proof of quantum advantage.

## LRZ

Use the completed V8.4 cache; no additional dataset download required
when the pinned model is already cached locally. Run tests first:

```bash
git fetch origin
git switch --track origin/research/v890-quality-hybrid
export PY=.venv-qcenn/bin/python
export PYTHONPATH=src:scripts:examples
OMP_NUM_THREADS=2 "$PY" -m pytest -q tests/test_qcenn_v890.py
mkdir -p logs
export V890_CACHE=results/v840-dolly-cache
export V890_RUN=results/v890-quality
nohup bash scripts/v890.sh compare --gpus 8 --cpus 320 \
 --qubits 4 6 --seeds 890 891 --alpha .1 --rounds 2 \
 --steps 512 --batch 8 --lr .001 --eval-interval 64 \
 --validation-blocks 256 --new-tokens 96 --limit 50 \
 --timeout 7200 --total-timeout 21600 > logs/v890-quality.log 2>&1 &
```

All eight independent training trials use separate leased GPUs. The
launcher automatically evaluates all heldout candidates, then compares
the validation-selected quantum and classical candidates with the
untouched and removed-branch model on 10 sentence probes and all seven
FastEval-50 tasks. It verifies the quantum branch circuits with an
independent statevector and 4096-shot Aer sample on a real model prompt.
Quality gate: heldout NLL increase <=0.15, positive branch benefit
>=0.001 NLL relative to removal, FastEval average accuracy decrease
<=3 percentage points, full benchmark coverage, circuit parity,
complete sentence suite and basic no-new-empty/repetition/lexical-check guards. These are development diagnostics; actual
sentence correctness must be inspected. A passed gate does not imply
an improvement over the untouched teacher. Do not select by test results.
Public benchmark contamination from pretrained weights is unknown.

```bash
tail -f logs/v890-quality.log
jq '{status,stages,failures}' results/v890-quality/pipeline-report.json
jq '{status,selected,quality_gates}' results/v890-quality/report.json
ROOT=results/v890-quality
export V890_RUN="$ROOT/$(jq -er '.selected.quantum' "$ROOT/selection.json")"
jq -r '.rows[] | [.prompt,.base.text,.hybrid.text,.removed.text] | @tsv' "$V890_RUN/sentences.json"
bash scripts/v890.sh generate --device cuda:0 --engine exact \
 --prompt 'What is artificial intelligence?' --new-tokens 96
bash scripts/v890.sh generate --device cpu --engine aer --shots 1024 \
 --threads 16 --prompt 'What is a photon?' --new-tokens 16
```

The measured generation path executes the quantum branch circuits,
not the entire LLM as a quantum circuit. It includes a circuit per
selected layer and token activation; use a short prompt and output.
If quality is preserved, perform separate fresh runs with alpha .25,
then .5 and 1.0, using validation and fixed untouched baseline gates.
Even alpha=1 replaces only the selected layer outputs, not the entire
decoder. No automated full-quantum conversion or quality guarantee.
All current LRZ performance, native Qiskit/Aer tests, and generation
quality remain pending until execution.

Before training, inspect the untouched model:
```bash
bash scripts/v890.sh base-generate --device cuda:0 --prompt 'What is artificial intelligence?' --new-tokens 96
```
The report uses PRESERVATION_PASS_DIAGNOSTIC, not a claim of improved
intelligence. It also reports quantum-minus-classical matched-width
differences. The simple lexical checks for Vienna, light and 80 are
only development probes; they can accept incorrect text and do not
replace human assessment. If alpha=1 and reconstruction capture is
disabled, the selected original MLP is skipped; all other classical
layers remain.
