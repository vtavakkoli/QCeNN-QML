# QCeNN V8.7 | 32-qubit masked diffusion

V8.7 uses 32 logical qubits for each predicted token. The training simulator and Aer decoder implement the same marginal over every valid SmolLM2 ID. The model generates short controlled sentences but failed the external question answering test. This is a hybrid CPU simulation experiment. The results provide no evidence of a practical quantum advantage.

## First run on qlm2

From the repository root, copy QCeNN-V870-32Q.zip there or reuse the local SmolLM2 Instruct tokenizer from V8.6, the V8.3 cache or V8.5 runs.

```bash
git fetch origin
git switch research/v870-32q-diffusion
export PY=.venv-qcenn/bin/python
export V870_RUN=results/v870-32q
bash scripts/v870.sh setup --train-if-missing
bash scripts/v870.sh generate --engine mode \
  --prompt 'Write a short sentence about a cat near a river.'
bash scripts/v870.sh generate --engine aer --shots 256 --threads 1 \
  --prompt 'Write a short sentence about a cat near a river.'
bash scripts/v870.sh verify
jq '{status,worst_tv,registers}' "$V870_RUN/model/verify.json"
```

Setup first checks for a usable checkpoint. Otherwise it checks the original ZIP digest and installs the selected model under the run's model directory. With the optional training flag and no ZIP, setup trains seed 870 offline with 2,200 CPU steps. Pass `--tokenizer /path/to/tokenizer.json` for a custom location. Use plain `setup` to avoid starting training. The ZIP is distributed separately from the source branch.

The fast decoder computes the most probable native token at each reveal via tensor contraction. The sample engine draws from that marginal. The Aer engine executes the 32-wire circuit with matrix product states and chooses the most frequent ID, breaking ties by lowest ID. A single shot draws one sample. The positions within each round are computed before their predictions are revealed together. A 14-position response uses 14 circuits and 3,584 shots at 256 shots per position. The host truncates at the first EOS. Reaching the block limit without EOS reports length. Use `--output path.json` for individual outputs.

## What was measured

The CPU run used Torch 2.10.0+cpu, tokenizers 0.23.3, Qiskit 2.6.1 and qiskit-aer 0.18.2. The selected quantum checkpoint contains 501,712 trainable parameters. Its SHA-256 is `4b1fb22becef5030c833549e976a060a558725dc4ce79c0b8f200772dabb78fb`. A separate offline training run reproduced this checksum. Other runtimes and devices may differ.

These are 256-shot Aer outputs from this checkpoint. The first two prompts require a complete answer absent from the training set.

| Prompt | Measured text | Exposure |
|---|---|---|
| Write a short sentence about a cat near a river. | The cat is sleeping near the river. | Held-out pair |
| Could you compose a line about a dog near a tree? | The dog is playing near the tree. | Held-out pair and phrasing |
| What is artificial intelligence? | Artificial intelligence lets computers learn from data and solve problems. | Training example |
| What is a photon? | A photon is a particle of light. | Training example |
| Write two sentences about a rainy day. | Rain taps on the window. Children jump in puddles. | Training example |
| What is the capital of Austria? | The capital of Austria is Vienna. | Training example |

### Matched trials

Each row used 1,327 training prompts, 69 validation prompts, batch 64, 2,200 AdamW updates, initial LR 0.045 and cosine decay. All modes shared the split, inputs, initial parameters, corruption draws and optimization schedule within each seed. The lowest fully masked validation token loss selected the checkpoint at 200-step intervals and the winning seed for each mode. Test metrics use exact tensor mode with four rounds and reveal seed 870. The reference must match every token through EOS. The six Aer demonstrations above are separate measurements.

| Mode | Seed 870 | Seed 871 | Seed 872 | Mean exact on 93 prompts |
|---|---:|---:|---:|---:|
| Quantum | 75 | 73 | 74 | 79.57% |
| Classical dephased | 71 | 73 | 75 | 78.49% |
| Classical direct | 61 | 63 | 63 | 67.03% |

The dephased control independently trains a classical stochastic model. It propagates probabilities using squared gate entries and removes interference between recurrent rotations. The direct control independently trains the classical angle features with both diffusion branches tied. With identical output banks the distribution becomes independent of the quantum register. Unused parameters remain allocated. This compares against the direct path in this model, without testing a competitive pretrained classical LLM.

The coherent circuit won one seed, tied one and lost one against the dephased control. The validation-selected quantum and dephased models both scored 75/93. Three runs do not establish an interference benefit. Repeated seeds evaluate the same prompts. The prior eight-qubit sentence specialist scored 91/93 with a separate restricted vocabulary at every position. V8.7 expanded the output space and reduced accuracy on this task.

The selected quantum model scored 33/48 on held-out animal plus attribute or place combinations and 42/45 on new phrasings with familiar answers. The transfer panel, 32/48, reuses the 48 unseen combinations with a different instruction pattern. Keep it separate. Removing prompt content reduced the combined result to 0/93. With the trained weights frozen, resetting memory to zero gave 49/93, removing the context signal gave 5/93, skipping inter-cell links gave 8/93, and fixing diffusion wires to zero gave 5/93. These interventions measure sensitivity to changes at inference. The independently trained controls provide the more informative comparison.

### External instructions

All nine trials scored **0/64** on the external Databricks Dolly open QA subset. Exact match is strict and can reject valid paraphrases. The raw generations also include incoherent text. A pilot that ignored input IDs absent from training also scored zero. The final implementation gives every ID its own base-4 input code. The external test was inspected during development and is an exploratory stress test. It is not a fresh confirmatory benchmark.

The source is databricks/databricks-dolly-15k, filename databricks-dolly-15k.jsonl, SHA-256 `2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec`. Select open_qa records with empty context, prompts of 4–48 tokens and answers of 2–13 tokens. Exclude normalized prompts or answers appearing in the synthetic corpus. Deduplicate normalized prompts, sort by SHA-256, take 64. Reports retain zero-based source indices, prompt hashes and generated text. No external records entered training.

## Circuit and verification

| Register | Wires | Function |
|---|---:|---|
| Recurrent memory | 8 | Two wires in each of four cells undergo three RY and CX upload stages without resets and a final slot-dependent rotation |
| Context | 4 | One RY per cell controlled by the local two-wire memory state |
| Diffusion | 4 | Context-controlled rotations use mask count and position, followed by CX links between cells |
| Native vocabulary | 16 | Four groups of four output bits each use a conditional rotation tree |

Each cell occupies eight consecutive wires. Memory is recurrent within a token circuit. The host recomputes it from the prompt on each call. There is no long-lived quantum state between output tokens. Host features include static positional weights, three groups of prompt tokens, visible answer features and a learned residual for each of the 268 training IDs. Each of the 49,152 inputs has a distinct eight-digit base-4 feature vector. The first output nibble excludes only prefixes 11, which would encode IDs 49,152–65,535. There are no position-specific token lists, external teacher weights or text templates at inference. The four output groups are conditionally independent given the four diffusion bits. Full token coverage does not provide general language knowledge.

For verification, Torch contracts each local two-wire recurrence, traces memory and context, applies the coupled diffusion permutation, and sums over 16 routes. Qiskit Aer independently simulates the compiled 32-wire circuit. The verifier traces the returned matrix product state over all hidden wires and compares all 65,536 bit patterns. One prompt gave 14 all-masked checks and seven partially revealed checks. The worst total variation on legal IDs was 9.67e-11 and absolute invalid mass stayed below 2.0e-16. Each checked distribution had 49,152 positive legal entries in double precision. The first compiled circuit used 176 RY and 159 CX gates at depth 75. The measured QPY export contains the first slot. There was no QPU execution.

## Reproduce the study

```bash
PYTHONPATH=src:scripts:examples "$PY" -m pytest -q tests/test_qcenn_v860.py tests/test_sentence_v860.py tests/test_qcenn_v870.py
export V870_RUN=results/v870-study-new
mkdir -p logs
nohup bash scripts/v870.sh study --seeds 870 871 872 \
  --tokenizer results/v870-32q/model/tokenizer.json \
  --dolly /path/to/databricks-dolly-15k.jsonl \
  > logs/v870-study.log 2>&1 &
tail -f logs/v870-study.log
```

Use a fresh directory. Replace the Dolly path, or omit the option to run synthetic tests alone. The sequential study includes validation-based selection, held-out tests and selected quantum circuit verification. `--device cuda` is optional for tensor training and scoring. Verification uses CPU Aer. Fresh checkpoints are created by `train --mode quantum --seed 870` for single-model experiments. The complete ZIP also contains study/ with all nine checkpoints. Extract with `unzip -n QCeNN-V870-32Q.zip -d results` and inspect the original results.

```bash
jq '{status, selected, paired}' results/v870-32q/study/report.json
jq '.trials["quantum-s870"]' results/v870-32q/study/report.json
```

The evaluate, benchmark and verify commands write new reports. Use a copy to retain the supplied evidence unchanged.
