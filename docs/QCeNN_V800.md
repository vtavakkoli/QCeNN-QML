# V8.0 quantum next-token circuit

V8.0 asks whether a classical token embedding can feed a coherent sequence model that emits a vocabulary ID at terminal measurement. It implements this boundary for **one token per circuit**. The CPU experiments below show controlled recall and substantial failures on new questions. This is a small research language model.

## What runs where

* **Input embedding.** Read only the 49,152 × 576 SmolLM2-135M-Instruct input tensor and tokenizer. Normalize each row and learn token-local maps to rotation angles. At load time, bind them to a lookup table independently of the prompt. The input also specifies position through a fixed lag scale and different tables for the latest positions. With four recent positions and four control bits, 737,280 of 737,616 trainable scalars belong to embedding maps. The remaining 336 are phase and final rotation parameters. Some control slots are unreachable on early wires.
* **Quantum forward.** The 16 wires are both the processing register and the token. On each wire, play the embedded tokens oldest first as a sequence of controlled RY and RZ operations, then apply a final controlled RY. Each RY can depend coherently on the preceding four output wires. RZ changes relative phase so successive rotations can encode order. Earlier output wires remain unmeasured controls. There is no classical attention, hidden-state update, MLP, projection to logits, softmax, retrieval, teacher call or fallback in the circuit path.
* **Vocabulary.** Wire 0 is the most significant token bit. When it is one, every RY on wire 1 has angle zero. RZ preserves zero, so the prefix 11 is impossible on an ideal circuit. The other three prefixes each cover 16,384 IDs. All 16 wires are measured together. This uses 16 of the 24 available logical wires and needs no flag or postselection. Invalid results cause an error.
* **Readout.** The default Aer mode takes one measured integer as the next token. Multiple shots explicitly introduce classical counting and mode selection. The host tokenizes, assembles gates, runs the simulator, appends each measured ID, checks EOS and starts the next circuit. This is a classical autoregressive loop. No physical QPU was used.
* **Training and diagnostics.** Classical AdamW differentiates an exact PyTorch contraction. Once a control prefix is fixed, later gates never modify those control bits. This lets the simulator multiply conditional Born probabilities for the target ID. Exact generation enumerates all valid probabilities and chooses the joint mode. FastEval ranks candidate continuations by average token log probability. Both are classical diagnostics. The strict single-shot path calls neither. No quantum advantage or transfer of the pretrained transformer blocks is implied.

The rotation sequence uses the idea of [data re-uploading](https://doi.org/10.22331/q-2020-02-06-226). Recent [quantum-native language modeling work](https://arxiv.org/abs/2610.12806) reports limited memory and motivates testing word order and unseen prompts separately. V8.0 uses unitary gates throughout each token circuit. V6.8 already provided a coherent token tree. V8.0 uses the token register itself for ordered processing and removes the separate context sum at readout. V7.1 retains a classical output matrix and V7.2 retains most of a classical transformer.

## Run from the repository root

Use the existing QCeNN environment or install the repository extras. The local CPU runs used Python 3.12, PyTorch 2.10.0, Transformers 5.25.1, Qiskit 2.6.3 and Aer 0.18.4. The decoder tests also pass with the accelerated pins 2.6.1 and 0.18.2. FastEval needs pyarrow for PIQA. The scripts default to .venv-qcenn/bin/python and respect PY.

```bash
git pull --ff-only origin main
export PY=.venv-qcenn/bin/python
export V800_RUN=results/v800-definitions
# Train into a new directory, or skip this command after extracting the checkpoint.
bash scripts/v800.sh train --steps 2048 --eval-interval 256 --cosine
bash scripts/v800.sh aer --shots 1 --threads 4 --output "$V800_RUN/direct.json"
bash scripts/v800.sh aer --shots 4096 --threads 4 --output "$V800_RUN/count-mode.json"
bash scripts/v800.sh exact --prompt 'Explain a qubit in one short sentence.'
bash scripts/v800.sh probe
bash scripts/v800.sh fast50
```

The train command uses a pinned Hugging Face model revision. A local directory with model.safetensors and tokenizer files works via --model. Existing checkpoint directories are protected. Keep candidate.pt, training.json and tokenizer together. The loader verifies their checksums. Trace JSON contains per-step token IDs, counts, seeds, circuit size, depth, timing and accepted fraction for Aer. Count mode uses the smallest ID to break ties. Exact and Aer traces use different filenames. Set --output to retain multiple runs with the same engine. FastEval defaults to PIQA. Set V800_TASK to another supported task name for a separate report.

## CPU results

The definitions split used 116 training questions and 12 validation questions about the same eight facts. Selection used validation NLL only. The probe used a different question template. Model answers sometimes substitute another particle with high confidence.

| Experiment | Observation |
|---|---|
| Definitions, 512 steps | Validation NLL 0.1070. Ideal mean probability of sampling a complete reference including EOS was 24.2%. |
| Definitions, 2,048 steps with cosine decay | Validation NLL 0.0600. The same probability was 38.2%. Exact mode reproduced all eight familiar definitions. All eight unfamiliar prompts repeated familiar definitions. |
| Qubit prompt, longer checkpoint | One Aer shot per token failed at seed 7. The ideal probability of the entire reference was 22.2%. The 4,096-shot count mode produced “A qubit can be in a superposition of zero and one.” in 15 circuit calls including EOS. |
| Circuit cost, longer checkpoint | Depth 17,130–20,991 in RY/RZ/CX plus measurements. 61,440 total shots, all accepted. About 4.2 s compilation and 32.6 s simulation on the test CPU. |
| PIQA-50, longer checkpoint | 26/50, 52%, approximate Wilson 95% interval 39–65%. Two prompts exceeded 48 tokens. |
| Separate Dolly run, 512 training and 32 validation conversations | 512 steps, seed 680, context 64, learning rate 0.002, batch 64, evaluation every 128 steps. Best validation NLL 8.103 at step 256. PIQA 28/50, 56%, Wilson 95% interval 42–69%. The quantum computing prompt yielded repetitive, incoherent text. |

PIQA used lighteval/piqa validation revision 41782e6bf0ef7de82a2ca8a9feb1dca042837fae, seed 12345 and exact scoring. Both intervals include random choice at 50%. The single-shot estimates multiply ideal probabilities along each reference, including EOS. They are separate from empirical shot counts. The low definition NLL does not establish general QA ability.

## Ordered word test

The first color-pair experiment produced 1/8 exact matches and frequently reversed the words. A new animal-pair experiment compared four and twelve position-specific input tables on the same split. Four produced 2/8 and twelve produced 5/8. These are exploratory exact-mode results on eight held-out combinations, with a single seed and no proof of robust generalization. Each run trains on 48 ordered pairs, selects by eight validation pairs, and scores the last eight only after training. The evaluation checks both words and EOS.

```bash
export PYTHONPATH=src:scripts:examples
mkdir -p results
"$PY" examples/v800_pairs.py --animals > results/v800-animals.jsonl
for recent in 4 12; do
    run="results/v800-animals-$recent"
    "$PY" -u scripts/run_qcenn_v800.py train --run "$run" --recent "$recent" \
      --chat-file results/v800-animals.jsonl --examples 48 --validation 8 \
      --steps 1024 --cosine --eval-interval 128 --seed 800
    "$PY" examples/v800_pairs.py --animals --run "$run"
done
```

## Eight-GPU training experiment

Only run this inside an allocation with eight visible GPUs. This is a proposed scale test. The LRZ CUDA/NCCL launch has not been validated. Each rank simulates the same quantum circuit on a different batch with a distinct sample stream. Only gradients synchronize and rank zero writes the validation-selected checkpoint. CPU Aer inference stays separate. One process per GPU with four CPU threads avoids launching hundreds of redundant copies. The default global batch is 256. Watch held-out generation before increasing the budget.

```bash
mkdir -p logs
export V800_RUN=results/v800-dolly-r1
nohup bash scripts/v800.sh chat8 --recent 12 --cosine > logs/v800-dolly-r1.log 2>&1 &
tail -f logs/v800-dolly-r1.log
# After V8_FINISH
bash scripts/v800.sh exact --prompt 'Explain quantum computing in simple words.' --new-tokens 64
bash scripts/v800.sh fast50
```

Set CHAT_FILE to supply JSONL rows with instruction, optional context and response. Otherwise chat8 downloads databricks/databricks-dolly-15k at a pinned revision. For custom single-device training, run scripts/run_qcenn_v800.py train with --chat-file, --run and --device cuda:0. Model and dataset terms apply separately. SmolLM2-135M-Instruct is Apache-2.0 and Dolly 15k is CC BY-SA 3.0. Original QCeNN-QML contributions remain subject to the repository non-commercial research and paid commercial license. See LICENSE, NOTICE.md and CITATION.cff.
