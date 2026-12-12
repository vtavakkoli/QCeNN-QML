# QCeNN V8.6 sentence generation

This experimental model writes short English sentences about animals and a small set of science, weather, geography and everyday topics. Try changing the animal, adjective or location. The strongest evidence of composition is a sentence whose full answer was withheld across all training prompts. The model learns the same action for each animal. It cannot reliably write on arbitrary subjects or answer new factual questions.

The sentence specialist lives alongside the larger recurrent V8.6 experiment in [QCeNN_V860.md](QCeNN_V860.md). It uses its own weights, architecture, command and output directory. V8.5 checkpoints remain usable with their original scripts.

## Run a downloaded checkpoint

Run from the repository root with the project's Python environment. The ZIP already includes the tokenizer and selected weights. Generation needs torch and tokenizers. Aer and verification also need Qiskit and qiskit-aer. No teacher, network, GPU or training corpus is needed for inference.

```bash
git fetch origin
git switch research/v860-sentence-generation
export PY=.venv-qcenn/bin/python
export V860_SENTENCE_RUN=results/v860-sentences
bash scripts/v860_sentence.sh setup
bash scripts/v860_sentence.sh generate --engine aer --shots 256 --threads 16 \
  --prompt 'Write a short sentence about a cat near a river.'
bash scripts/v860_sentence.sh generate --prompt 'What is a photon?'
bash scripts/v860_sentence.sh generate --prompt 'Write two sentences about a rainy day.'
```

### If training.json is missing

Git checkout supplies the source. The three inference files are `training.json`, `candidate.pt` and `tokenizer.json`. The usual location is `results/v860-sentences/model/`. The launcher also accepts the model directory directly via `V860_SENTENCE_RUN`.

The setup command checks an existing checkpoint first. Otherwise, it verifies the SHA-256 of the original `QCeNN-V860-Sentences.zip` in the repository root or `results/` and installs the model folder. Use `setup --archive /path/to/file.zip` for another location. To retain all the training reports as well, extract the complete ZIP using `unzip -n QCeNN-V860-Sentences.zip -d results`.

On a machine with earlier V8.5 runs, the following also works without a ZIP or network access.

```bash
bash scripts/v860_sentence.sh setup --train-if-missing
```

Only when the checkpoint and ZIP are absent, this option trains a new CPU model with seed 861 for 2,000 steps. It reuses the tokenizer from the V8.3 composition cache or a V8.5 trial. It does not import V8.5 model weights. Pass `--tokenizer /path/to/tokenizer.json` for a custom SmolLM2 Instruct tokenizer location. A partial checkpoint stops setup. Set `V860_SENTENCE_RUN` to a new directory to preserve the partial files.

### Example generations

Actual outputs with seed 860 and 256 Aer shots per position follow.

| Prompt | Generated text | Exposure |
|---|---|---|
| Write a short sentence about a cat near a river. | The cat is sleeping near the river. | New pairing and full answer |
| What is a photon? | A photon is a particle of light. | Training example |
| What is artificial intelligence? | Artificial intelligence lets computers learn from data and solve problems. | Training example |
| What is the capital of Austria? | The capital of Austria is Vienna. | Training example |
| Write two sentences about a rainy day. | Rain taps on the window. Children jump in puddles. | Training example |

The default `--engine mode` takes the largest marginal at each reveal using exact tensor contraction. `--engine sample` draws a token from the same distribution. `--engine aer` measures each token circuit and takes the most frequent address, breaking ties by smallest index. One shot samples that distribution. The seed affects reveal order and sampling. Add `--output example.json` for raw IDs, the stop reason and Aer counts. An unknown input token contributes no learned features. The warning for unseen tokens cannot detect every unsupported question.

## Reproduce the checks

These commands regenerate the reports in the configured run. To retain the supplied reports, run in a copy. `verify` reports circuit agreement, independently of linguistic correctness.

```bash
PYTHONPATH=src:scripts:examples "$PY" -m pytest -q tests/test_qcenn_v860.py tests/test_sentence_v860.py
bash scripts/v860_sentence.sh verify
bash scripts/v860_sentence.sh evaluate
bash scripts/v860_sentence.sh aer-evaluate --shots 256
bash scripts/v860_sentence.sh aer-evaluate --shots 1
jq '.results | map_values({correct,total,eos})' "$V860_SENTENCE_RUN/model/aer-256.json"
jq -r '.results[].rows[] | select(.exact==false) | [.prompt,.text,.answer] | @tsv' "$V860_SENTENCE_RUN/model/aer-256.json"
```

## Local CPU results

Three independently initialized runs used 1,327 synthetic training rows, batch 64, 2,000 optimization steps, and 69 validation rows. Validation negative log likelihood with all positions masked selected seed 861 at step 2,000. The tokenizer came from HuggingFaceTB/SmolLM2-135M-Instruct, revision 12fd25f77366fa6b3b4b768ec3050bf629380bac. No pretrained language model weights were used.

| Evaluation panel | Mode | Aer 256 | Aer 1 | Tensor samples, 8 draws per prompt |
|---|---:|---:|---:|---:|
| Unseen animal and attribute or place combinations | 46/48 | 46/48 | 39/48 | 301/384 |
| Reworded prompts with familiar answers | 45/45 | 45/45 | 41/45 | 339/360 |
| Same 48 held-out combinations with an unseen instruction pattern | 46/48 | 46/48 | 20/48 | 192/384 |

The first two panels form the 93-prompt test. The last panel reuses those 48 novel answers, so report it separately. The score requires exact token IDs through the first generated EOS, including punctuation. All 93 Aer responses stopped with EOS in both shot settings. At 256 shots the two test misses were “The small cat is sleeping on the sofa” (missing period) and “The sleepy cat is sleeping the the sofa”. No punctuation or grammar repair was used. Blind mode, with all prompt features removed, scored zero on every panel. These are narrow synthetic tests. The change from V8.5 includes a new dataset and decoder, so these numbers cannot establish a gain over V8.5 or quantum advantage.

## How generation works

The specialist has 1,216,194 trainable parameters. SmolLM2 token IDs select learned rotation contributions on the host. A weak positional taper encodes order. Visible tokens and a mask-count embedding condition the next denoising step. Four rounds reveal a randomly ordered 14-position block, including any slots past EOS. The decoder returns the prefix through the first EOS. The target length and reference answer never enter generation.

The host constructs angle tables for two route wires and six output address wires. Uniformly controlled RY gates prepare four routes and a conditional binary tree of token addresses. Torch training contracts the tree exactly and minimizes masked token loss. The marginal is classically tractable. Each slot has a training-derived alphabet of at most 50 tokens including EOS and ending punctuation. Unused addresses have zero probability. The host maps addresses to token IDs, without looking up sentences. This vocabulary restriction and repeated training patterns are strong inductive biases.

Verification compared 21 full address distributions on one prompt (14 masked positions and seven after partial reveal). The largest discrepancy between PyTorch and Qiskit Statevector was 1.82e-7. The shipped address circuit uses eight qubits. An optional coherent 16-wire ID load increases width to 24 and still uses the same restricted vocabulary. The checkpoint's 24-qubit circuit was exported as QPY only. A reduced native circuit is exercised by the tests. All reported Aer outputs use the compact circuit on a CPU simulator. There was no hardware run.

## Train from scratch

```bash
export PY=.venv-qcenn/bin/python
export V860_SENTENCE_RUN=results/v860-sentences-retrain
mkdir -p logs
nohup bash scripts/v860_sentence.sh study \
  --tokenizer results/v860-sentences/model/tokenizer.json \
  > logs/v860-sentences.log 2>&1 &
tail -f logs/v860-sentences.log
```

Choose a fresh run directory. Omit the tokenizer option to fetch the pinned tokenizer through huggingface_hub. The study trains three seeds sequentially, selects by validation loss, then runs the tensor evaluation, verification, and 256-shot Aer test. For a single model use `train --seed 861` with a fresh run path, then use `generate` with that same path. The default CPU setting uses one thread. CUDA training is optional. Different library versions and devices can change the results.
