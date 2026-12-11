# QCeNN V7.0 · 24-qubit sequence core

V7.0 is a hybrid language model with a unitary quantum sequence core and classical endpoints. It distills a new architecture from SmolLM2-135M-Instruct. No original attention, MLP, transformer block or classical recurrent state participates in student generation. The experiment establishes circuit feasibility on a simulator. It makes no claim of priority, quantum advantage, physical hardware performance or SmolLM2-level accuracy.

## Model boundary

1. **Classical input.** The SmolLM2 tokenizer formats the prompt. A frozen 49,152 × 576 embedding table, length normalization and a learned token-local 576 → 24 projection with tanh set RY angles. Distance from the next token contributes a fixed inverse fourth-root scale. This stage never mixes token vectors.
2. **Quantum sequence processing.** Each new next-token circuit begins at zero. Each token applies RY rotations and an intra-cell CZ ring to four six-wire cells. Thirty additional trainable RY/CZ layers then process those states. Inter-cell entanglement occurs only at the end, through a CZ ring on the first wire of each cell, followed by Hadamards on those four wires. The resulting connected circuit has 24 wires, no ancillas and one terminal measurement per wire. There are no intermediate measurements or classical hidden-state updates. Thirty circuit layers do not implement thirty Llama transformer blocks operator by operator.
3. **Classical output.** Each shot yields all 24 bits. The head computes all 63 nonempty parity means per cell from these same shots, for 252 features. A learned linear 252 → 576 projection, frozen SmolLM2 RMS normalization and tied vocabulary matrix produce logits. Greedy selection appends a token and starts a fresh circuit. No input embedding bypasses the circuit. The host stops at EOS or the specified token limit.
4. **Training.** PyTorch AdamW trains the embedding adapter (13,824 parameters), circuit angles (720) and output projection (145,152). The default loss mixes response cross-entropy with temperature-2 KL distillation from the frozen teacher. The pretrained teacher is used only while preparing training targets. Set `--kd 0` for the label-only control. Validation selects the lowest response NLL below initialization. A gain in this metric alone cannot establish answer quality.

## Two simulation modes

The default `--engine aer` transpiles the full circuit to RZ, SX, X and CX with terminal measurement and runs Qiskit Aer MPS. Each trace records counts, all shots, circuit width, depth, gate counts, seeds and timing. A failed measurement terminates generation. There is no fallback.

For training and the optional `--engine exact` diagnostic, independent cell statevectors suffice until the final ring. Conjugating a measured port Z by H and the ring yields a local X times Z on the two adjacent ports. For two cells the single neighbour occurs once. The expectation of this product factors over the pre-ring cells. Parities excluding the port are unchanged. This computes ideal output expectations with no shot noise and avoids allocating a dense 24-wire statevector. It does not execute the full circuit. Low-cost classical simulation follows from the restricted connectivity.

## Run on LRZ from Git

From a clean QCeNN-QML checkout, update the source once. If you already applied the archive patch, use a fresh checkout to avoid colliding with those local files. The Git version includes the V7.0 code and tests. Leave the patch in the archive unused.

```bash
git switch main
git pull --ff-only origin main
export PY=.venv-qcenn/bin/python
```

With a fresh Python environment, install dependencies using `"$PY" -m pip install -e '.[teacher,test]'`. Keep the existing CUDA-enabled PyTorch on LRZ.

### Choose one checkpoint source

**Use the downloaded checkpoint.** From the repository root, extract just the trained student and its tokenizer. Skip extraction if the directory already exists. This path needs no teacher download or retraining.

```bash
unzip -n QCeNN-V700.zip 'QCeNN-V700/definitions/*'
export V700_RUN=QCeNN-V700/definitions
```

**Train from Git.** No ZIP is required. This creates a fresh checkpoint from the 128-row definitions example using a pinned SmolLM2-135M-Instruct revision. Allow access to Hugging Face on first use or append `--model /path/to/local/SmolLM2-135M-Instruct`. The default CPU run follows the reported settings. For one allocated GPU append `--device cuda:0`. The launcher refuses to overwrite an existing training directory.

```bash
export V700_RUN=results/v700-definitions
bash scripts/v700.sh train
```

### Generate and check recall

Keep the same shell or export V700_RUN again. The launcher defaults to `results/v700-definitions` and uses `.venv-qcenn/bin/python` unless PY is set. Each generation command accepts `--prompt` and `--new-tokens`. The default prompt asks for a one-sentence qubit definition.

```bash
bash scripts/v700.sh exact
bash scripts/v700.sh aer --shots 4096 --threads 2
bash scripts/v700.sh probe
```

The exact command computes ideal expectations. Aer executes the connected 24-wire circuit with terminal measurements. The probe defaults to ideal expectations and checks eight familiar definitions with new wording and eight unfamiliar terms. Use `bash scripts/v700.sh probe --engine aer --shots 4096` for the slower measured version. The launcher writes `generation-exact.json`, `generation-aer.json` and `v700-probe.json` under V700_RUN. Specify distinct `--trace-output` paths for generation or `--output` paths for probes to preserve multiple runs.

### Train with other data

For a separate JSONL experiment, set CHAT_FILE to your dataset path and choose a new output directory. This example uses one allocated GPU.

```bash
export PYTHONPATH=src:scripts
"$PY" -u scripts/run_qcenn_v700.py train --run results/v700-chat \
  --chat-file "${CHAT_FILE:?Set CHAT_FILE to your JSONL file}" --examples 4096 --validation 256 \
  --device cuda:0 --threads 4 --seed 700 --steps 8192 --eval-interval 512 \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac
```

An existing local SmolLM2-135M-Instruct directory can be passed via `--model`. For larger experiments use `--device cuda:0` for training, with one run per visible GPU and distinct output directories. GPU speed and reproducibility on LRZ have yet to be verified. An input JSONL file contains one question per row with string fields `instruction`, optional `context`, and `response`. Supply at least the sum of `--examples` and `--validation` unique questions. The split removes duplicate normalized questions, then shuffles with the run seed. Shared facts are possible. Reserve independent topics outside this file to measure generalization. Context defaults to 48 tokens. The teacher cache stores one FP16 final state per response target. Very large corpora require additional RAM or separate sharding.

Tested locally with Python 3.12, PyTorch 2.10.0 CPU, Transformers 4.57.6, Qiskit 2.6.3 and Aer 0.18.4. Run `python -m pytest -q tests/test_qcenn_v700.py` for statevector parity, gradients, bit order, data alignment and measurement-only execution checks.

Original project files are subject to the QCeNN-QML non-commercial research and paid commercial license. See LICENSE, NOTICE.md and CITATION.cff. The [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) weights and tokenizer retain their Apache-2.0 terms.

## First CPU experiment

The 512-step seed-700 run used the 128 question/response rows from the V6.8 definitions example. It trained on 116 questions and selected step 448 by response NLL on 12 other questions (0.06542 nats per target). They share the same eight facts. The checkpoint was frozen before free generation.

| Generation mode | Exact matches on eight reworded definitions |
| --- | ---: |
| Ideal expectations | 7/8 |
| Aer MPS, 1,024 shots per token | 5/8 |
| Aer MPS, 4,096 shots per token | 6/8 |

Each prompt starts at seed 700, incrementing by one per sampled circuit. These are single runs. In the 4,096-shot experiment the photon answer described a proton and the molecule answer continued after its correct first sentence. The qubit answer used 15 circuits including EOS, 61,440 total shots, all accepted, transpiled depth 1,677–1,893. Ideal generation failed on all eight unfamiliar concepts by inspection. Seven replies exactly copied a known definition and the eighth also began with an unrelated definition. These checks do not demonstrate general question answering or improved accuracy over V6.8.
