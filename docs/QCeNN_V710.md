# V7.1 multiscale quantum sequence model

V7.1 keeps the frozen SmolLM2 embedding and vocabulary head, classical input and output adapters and connected 24-wire RY/CZ circuit of [V7.0](QCeNN_V700.md). The last eight tokens each get a layer. Earlier tokens share layers by lag, from 9–16 through 513–1024. The compiler sums same-axis rotations within each band before applying the CZ ring. It scales older bands by the inverse fourth root of their width relative to eight, in addition to the token distance scaling. The 1,024-token configuration uses at most 15 input layers plus 30 learned layers and the terminal coupling and measurement. Grouping reduces order information within each band. Training adds cosine learning-rate decay.

## LRZ

Run from the checkout with the V7.0 environment. FastEval also requires pyarrow. Use a fresh directory per training run. The definitions experiment repeats V7.0's split and seed.

```bash
export PY=.venv-qcenn/bin/python
export V710_RUN=results/v710-definitions
bash scripts/v710.sh train --device cuda:0
bash scripts/v710.sh exact
bash scripts/v710.sh aer --shots 4096 --threads 2
bash scripts/v710.sh probe
bash scripts/v710.sh fast50 --device cuda:0
```

For broader instruction training use the following independent experiment. The default data source is [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) at revision bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a (CC BY-SA 3.0). Set CHAT_FILE to use local instruction/response JSONL with optional context. The launcher samples 4,096 training questions and 128 validation questions, caps responses at 64 tokens and runs 8,192 steps. The first run downloads the teacher and data unless cached. Use --model with a local teacher directory if needed.

```bash
export V710_RUN=results/v710-chat
bash scripts/v710.sh chat --device cuda:0 --threads 4
bash scripts/v710.sh exact --prompt 'Why does ice float on water?'
bash scripts/v710.sh fast50 --device cuda:0
```

FastEval uses the seven V6.5 source adapters, 50 items each, seed 12345, ideal quantum expectations and mean answer token log likelihood. Inspect each JSON under the run's fast50 directory for question hashes, dataset revisions, prompt truncation and accuracy. Compare runs only on matching items. For a V7.0 baseline set V710_RUN to the existing V7.0 directory for fast50. Generation and training outputs follow V7.0 conventions. The probe is limited to the definitions experiment.

## First CPU run

Using the same 116 training and 12 validation prompts as the V7.0 definitions run, seed 700, 512 steps, validation selected step 448 at 0.04593 nats per target. Ideal recall was 8/8. All eight unfamiliar concepts repeated a known answer. The 4,096-shot qubit example produced the reference answer with transpiled depth 1,005 per token. On 350 matched FastEval questions the bundled V7.0 and V7.1 students scored 75 and 77 respectively, near random choice. V7.1 retained all initial prompts. These results concern the definitions model only. The separate Dolly path received a 16-step smoke test.
