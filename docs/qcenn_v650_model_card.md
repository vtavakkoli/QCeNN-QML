---
license: other
license_name: qcenn-qml-non-commercial-research
license_link: LICENSE
tags:
- quantum-machine-learning
- qiskit
- text-generation
---

# QCeNN V6.5 · Qwen3.5-0.8B distilled circuit candidate

V6.5 distils a Qwen3.5-0.8B hybrid teacher into a smaller next-token circuit. Classical tokenization and gate binding encode the prompt. Trained gates compute the next-token distribution. Classical decoding turns sampled token IDs into text. Autoregressive generation repeats the circuit for each token. The frozen bundle runs independently of the teacher.

Training and simulation run on conventional processors. The exact engine samples from classically computed circuit probabilities. The Aer engine executes the full gate circuit in a simulator and reads terminal measurements. This is a research diagnostic. Qwen capability retention and deployment readiness remain unverified.

## Recorded evaluation

Run status is **<!-- STATUS -->**. The scores use the recorded FastEval continuation-likelihood protocol and rolling context. The results folder contains available task reports and paired teacher comparisons. A missing comparison appears as a dash.

<!-- RESULTS -->

## Standalone inference

From the downloaded folder:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python scripts/run_qcenn_v650.py generate --root . \
  --device cpu --engine aer --new-tokens 1 --prompt "Explain quantum computing."
```

QCeNN-QML by Vahid Tavakkoli (2026). See the [license](../LICENSE), [citation](../CITATION.cff) and [repository](https://github.com/vtavakkoli/QCeNN-QML). The included tokenizer comes from [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) under its upstream Apache-2.0 license.
