# QCeNN V8.3 · Position-conditioned quantum diffusion

V8.3 is a small experimental masked language model. The intended question
is whether preserving token position helps a circuit learn composition.
Treat the 75% threshold as a diagnostic for exact copying. The measured
and repeated results below do not support scaling to a general language
or decision model yet.

## Circuit

A frozen SmolLM2-135M-Instruct input embedding maps each token to local
rotation angles. The projection is specific to the target slot. Learned
coefficients weight each input position independently for every rotation.
A target bias and an embedding of the mask count set the initial angles.
Adjacent RY gates on the same wire commute, so their angles are summed
on the host before circuit construction. Each layer then applies an RY
bank and a CNOT ring to the memory. The output uses a direct token
rotation path, memory-controlled rotations and a table controlled by
the previous output bits. The optional `--routed` model uses one coherent
memory bit to select one of two direct rotation banks. Neither branch
receives the instruction type or an alignment label. This is a separate
experiment from the V8.2 pointer-generator. There is no pointer register.

The first two output bits cannot both be one, which leaves 49,152 valid
IDs. The circuit measures only the 16 output wires at the end. With
four memory qubits the circuit has 20 logical qubits. Output controls
preserve each memory basis state, so summing conditional bit-string
probabilities weighted by memory probabilities gives the exact output
marginal. Training uses this differentiable classical contraction and
AdamW. The host chooses the mask order and feeds back revealed tokens.
Each denoised position uses its own circuit. Beam decoding estimates
the most probable token through classical search. Sample decoding draws
from the contracted Born distribution. Aer runs the explicit circuit.
No physical QPU, pretrained language head or pretrained transformer is used.

## Reproduce the grouped comparison

Use the repository's existing Python environment with PyTorch, Transformers,
Qiskit and Aer. The first preparation needs the pinned SmolLM2 input
weights and tokenizer. The comparison launcher uses Linux CPU affinity.
Choose new cache and run directories for each experiment.

```bash
export PY=.venv-qcenn/bin/python
PYTHONPATH=src:scripts:examples "$PY" -m pytest -q tests/test_qcenn_v8*.py
export V830_CACHE=results/v830-group-space-cache
export V830_RUN=results/v830-group-space
bash scripts/v830.sh prepare-composition --answer-space
bash scripts/v830.sh compare --cpu-workers 4 --memory 4 --seeds 820 821 \
  --routed --steps 2048 --lr .012 --batch 32 --eval-interval 128 \
  --test-generations 32 --new-tokens 12 --min-heldout-exact .75 \
  --skip-fast --skip-verify
jq '{status, selected, heldout_exact_gate}' "$V830_RUN/report.json"
trial=$(jq -r '.selected[] | select(startswith("diffusion-"))' "$V830_RUN/selection.json")
export V830_RUN="$V830_RUN/$trial"
bash scripts/v830.sh generate --engine beam --seed 12345 --new-tokens 12 \
  --prompt 'Repeat these two words in reverse order: goat rabbit'
bash scripts/v830.sh repeat --engine beam --repeats 8
bash scripts/v830.sh repeat --engine sample --repeats 32
bash scripts/v830.sh verify --shots 2048 --threads 1 --seed 12345 \
  --prompt 'Repeat these two words in order: rabbit goat'
bash scripts/v830.sh heldout --engine aer --shots 1 --threads 1 --seed 12345 \
  --test-generations 32 --new-tokens 12 --output "$V830_RUN/heldout-aer.json"
```

For a leased GPU run, replace `--cpu-workers 4` with `--gpus 4 --cpus 320`.
The CPU comparison was exercised locally. LRZ GPU timing and DDP remain
unverified. Existing V8.1 and V8.2 standard caches work with the V8.3
trainer. Omit `--answer-space` for standard tokenization. The option
adds one space to the start of each training and scoring answer. This
changes target IDs and lengths. It is an explicit preprocessing ablation.

For the legacy pairs experiment use `prepare-pairs --seed 800` with
or without `--answer-space`, then `compare --cpu-workers 4 --memory 4
--seeds 810 811 --new-tokens 12 --test-generations 8 --min-heldout-exact
.75 --skip-fast --skip-verify`. Defaults are 1,024 updates, LR .025,
batch 32 and three layers. The single-bank model has 70,780 trainable
parameters. For a memory-only ablation use `train --memory 4 --no-direct`
without routing. General instruction JSONL and Dolly preparation remain
available via `prepare`. Use a smaller learning rate pilot and separate
benchmarks before interpreting language quality. Exact copying thresholds
do not measure open-ended quality.

## CPU pilot

All results below require the exact expected token IDs and EOS. No
test answers were used to select checkpoints. For each objective the
minimum average of causal and masked validation NLL selected the
checkpoint and seed. This shared criterion can penalize a causal model
when it sees masked inputs. It does not maximize each model's generation
accuracy. The full vocabulary was used in every trial.

The V8.2 grouped task contains 192 training, 32 validation and 32 test
prompts. Each unordered pair belongs to just one partition. There are
16 test groups and 32 prompts, including 15 forward and 17 reverse
instructions. Both arms use the V8.3 routed model with 111,116 trainable
parameters, 48 context slots and four answer slots. Each cell below is
the number correct out of 32 using beam width 16 and seed 12345.

| Answer encoding | AR 820 | AR 821 | Diffusion 820 | Diffusion 821 |
| --- | ---: | ---: | ---: | ---: |
| Standard | 15 | 16 | 5 | 6 |
| Leading space | 17 | 15 | 26 | 15 |

For the space-prefixed targets, validation selected seed 820 in both
arms. The diffusion model got 9/15 forward and 17/17 reverse prompts.
The primary fixed schedule reused the same seed across prompts. A
single simulated Aer shot per position gave 13/32 diffusion and 0/32 AR
under this shared seed. Repeated trials below vary seeds by prompt and
repetition. They reuse the same 32 examples, so they estimate sensitivity
to decoding and do not increase the number of independent test groups.

| Repeated decoding | AR | Diffusion |
| --- | ---: | ---: |
| Beam, 8 schedules per prompt | 136/256 | 183/256 |
| Born sampling, 32 trials per prompt | 157/1024 | 170/1024 |

The legacy eight-prompt test gave identical AR and diffusion counts on
each split. Standard answers yielded 6, 8 and 5 out of 8 for split seeds
800, 831 and 832. Leading-space answers yielded 8/8 on each. This second
format was tried after seeing first-word tokenization errors on legacy
split 800. The improvement is sensitive to preprocessing. No consistent
diffusion advantage or quantum advantage has been established.
