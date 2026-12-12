# QCeNN V8.5 · Quantum address denoising

V8.5 tests why the V8.3 composition model sometimes emits unrelated tokens
such as “gig” when a word from the prompt is required. It reuses the V8.3
masking, frozen input embeddings, grouped split and evaluation protocol.
The V8.4 teacher and hierarchical codebook remain separate experiments.
This pilot uses no teacher and learns from 192 short training examples.

## Model

Each query predicts one masked answer slot. A token-local projection of
the frozen embedding contributes rotations, weighted by input position
and target slot. Adjacent RY contributions are summed on the host.
Learned offsets depend on the target slot and number of masks. No
instruction label, word parser, target alignment or reference length
enters inference.

A binary tree of controlled RY gates prepares an address register. A
positive address d loads the token at distance d from the end of the
fixed history. The history includes the chat template and may include
completed answer blocks. Visible tokens inside the current block affect
the angles but are excluded from the copy table. Address zero, padding,
out-of-history addresses and source EOS activate a shared generative
distribution instead. Termination must be learned. The generator uses
prefix-conditioned RY gates over 16 wires. Excluding prefix 11 leaves
49,152 valid outputs. The default uses one prefix control. The address
controls the output gates directly, without a separate flag qubit.

With address probabilities p(d), history token h(d), generative paths G
and generated distribution g, the training probability is

    P(y) = g(y) sum_{d in G} p(d) + sum_{d outside G, h(d)=y} p(d).

Repeated source IDs therefore add probability. The loss is negative log
likelihood of the observed token. No attention head, separate retrieval
system or external model chooses a token during emission. The PyTorch
contraction and AdamW are classical. Beam search is approximate classical
decoding, sample uses Born probabilities and Aer executes a circuit
with terminal measurements on output wires only. A host schedules masks
and feeds results back. There is one circuit per queried position.

Four address qubits cover the last 15 history slots and use 20 qubits
total. Eight cover up to 255 slots, limited here by the 48-slot history,
and use 24 qubits total. The latter has a much larger rotation table.
The widths differ in both reach and parameter count. The generator-only
control disables all copies, leaving address parameters ineffective.

## LRZ replication

Start at the repository root with a free GPU allocation. The V8.3
composition cache can be reused, including its answer_space flag.
Use a fresh output directory for each run. Logs are created by the shell.

```bash
git fetch origin
git switch research/v850-quantum-diffusion
export PY=.venv-qcenn/bin/python
export V850_CACHE=results/v830-composition-cache
export V850_RUN=results/v850-composition
mkdir -p logs
PYTHONPATH=src:scripts:examples OMP_NUM_THREADS=1 "$PY" -m pytest -q tests/test_qcenn_v850.py
jq '{version,answer_space,grouped_composition,statistics}' "$V850_CACHE/cache.json"
nohup bash scripts/v850.sh study --gpus 8 --cpus 320 > logs/v850.log 2>&1 &
tail -f logs/v850.log
```

If the input cache is absent, use a fresh V850_CACHE path and run
`bash scripts/v850.sh prepare-composition` first. The default preparation
includes the leading space. The grouped study is only meaningful with
matching data. The original source SHA-256 is
`527dae9bfdbfcb170e590d16d675652e4ade010871a05b34cdba74b1675cde08`.
The standard training cache format is shared with V8.3. Linux CPU users
can replace the GPU options with `--cpu-workers 4`.

Study runs AR and diffusion at q4 and q8 for seeds 820 and 821, each
with 256 steps, batch 32, LR .01 and validation every 64 steps. It then
runs a separate CPU audit of the validation-selected checkpoint per
objective and width. A failed gate is reported in JSON even when the
process exits normally. The study skips FastEval and explicit circuit
verification. Run verification separately as shown below. To reproduce
the generator-only control set a new V850_RUN and use `compare --no-copy
--memory 4 --seeds 820 821 --cpu-workers 4 --min-heldout-exact .75
--skip-fast --skip-verify`. For general instruction data use the separate
prepare and compare commands without the composition gate or audit.

```bash
jq '{status,heldout_exact_gate,paired_objective_comparisons}' "$V850_RUN/report.json"
jq '{status,trials}' "$V850_RUN/reliability.json"
ROOT="$V850_RUN"
trial=$(jq -er '.selected[] | select(startswith("diffusion-q4-"))' "$ROOT/selection.json")
export V850_RUN="$ROOT/$trial"
bash scripts/v850.sh generate --engine beam --seed 12345 --new-tokens 12 \
  --prompt 'Repeat these two words in reverse order: goat rabbit'
bash scripts/v850.sh generate --engine aer --shots 1 --threads 4 --seed 12345 \
  --new-tokens 12 --prompt 'Repeat these two words in order: shark rabbit'
bash scripts/v850.sh verify --shots 4096 --threads 4 --seed 12345 \
  --prompt 'Repeat these two words in reverse order: goat rabbit'
jq '{agreement,logical_qubits,gates,depth,invalid_shots}' "$V850_RUN/circuit-report.json"
bash scripts/v850.sh repeat --engine sample --repeats 32 --threads 1
```

Change q4 to q8 to inspect the other width explicitly. The study uses
each width's validation-selected seed. Its fixed 75% exact-token-plus-EOS
gate passes if at least one selected diffusion trial passes. The stricter
audit requires every selected diffusion width to achieve at least 75%
on each direction for both repeated beam and sampling. The audit uses
one slot per round, no refinement and 12 new tokens. It uses the same
schedule seeds as V8.3 repeat. The batched random stream for Born draws
differs from scalar repeat. To rerun the audit alone, restore V850_RUN
to the comparison root and run `bash scripts/v850.sh audit`.

## Local CPU results

The grouped data contain 192 train, 32 validation and 32 test prompts.
Each unordered pair belongs to one split. The test set contains 16 pairs
and was inspected in earlier versions. Results are regression diagnostics.
All eight trained trials got 32/32 with seed 12345 using beam width 16.
The matched q4 diffusion control with copying disabled got 5/32 after
validation selection. The table shows the selected models.

| Model | Beam | Born draws | New words | Changed instructions |
| --- | ---: | ---: | ---: | ---: |
| AR q4 s821 | 256/256 | 1024/1024 | 32/32 | 15/32 |
| AR q8 s820 | 256/256 | 1024/1024 | 32/32 | 16/32 |
| Diffusion q4 s821 | 256/256 | 998/1024 | 32/32 | 11/32 |
| Diffusion q8 s820 | 256/256 | 991/1024 | 32/32 | 16/32 |

The audit repeats 32 prompts with eight beam schedules or 32 sampled
trajectories each. AR always reveals left to right. Repeats do not
increase the independent test set size. Both transfer probes use the
same 16 new word pairs in both directions. The second probe changes
the wording to “Swap the two words” and “Keep the words in their original
order”. The 20-qubit model is the lower-cost diffusion option. The
results show strong template dependence and no advantage over matched
AR. Open-ended language quality, physical QPU behavior and LRZ GPU
performance are unverified.
