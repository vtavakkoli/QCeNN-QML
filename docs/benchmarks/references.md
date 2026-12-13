# Classical reference experiments

Read the [per-architecture matrix](../models/comparison.md) and [protocol rules](protocols.md) together. The comparisons below answer different scientific questions.

## Qwen3.5-0.8B

Keep native weights, tokenizer, context and position mapping fixed. In the [earlier six-layer study](../results/ledger.md#exp-139) calibration changed temperatures. [QCeNN-24](../QWEN35_HYBRID.md) also targets 18 recurrent mixers. Its classical expectation training differs from [measured arithmetic](../QWEN35_MEASURED.md). Partial WikiText reports recorded 8,128 predictions and zero measured circuits.

| Report | Native NLL | Final NLL | Nature |
|---|---:|---:|---|
| [QSV-X](../results/ledger.md#exp-004) | 3.66937 | 3.22583 | Partial, expectation |
| [QFull](../results/ledger.md#exp-005) | 3.66937 | 3.33758 | Partial, expectation |
| [QMemory](../results/ledger.md#exp-006) | 3.66937 | 3.33842 | Partial, expectation |

The earlier screen used a different native perplexity. Preserve its own baseline. Training exposure, runtime and measured fidelity require independent checks.

## SmolLM2-135M and branch removal

[Feasibility](../models/attention/smol-feasibility.md) estimates implementation costs. [V7.0](../QCeNN_V700.md) retains pretrained embedding and readout. [V7.2](../QCeNN_V720.md) replaces selected internal MLP computation. For [V8.9 hybrid](../QCeNN_V890.md), compare untouched, matched classical, removed and quantum branches with identical prompts. A removed contribution can still leave attenuation of the original path. Report the coefficient and retained compute. Match fitting data and parameters, and separately report actual wall time.

## Teacher, recurrent and diffusion controls

- [Laya](../LAYA_FAST50_LRZ.md) scores the pinned teacher and both students on identical cases. Gold-label accuracy and teacher agreement differ. The four-task fixed-gate release uses a separate checkpoint family. See [typed decisions](../results/ledger.md#exp-009) for the corresponding 250-field comparison.
- [Recurrent MNIST](../../evidence/recurrent-mnist-smoke/README.md) compares retention, reset, centroids and overlap controls. Different circuit counts preclude equal-cost claims. Equal-shot and equal-CX studies need fixed anchors.
- The [retired channel](../../results/benchmarks/2026-10-25/REPORT.md) has a matched classical replacement law. It cannot serve as the reference for learned V8 denoising.
- [V8.7](../QCeNN_V870.md) compares coherent, dephased and direct variants on the same splits. The selected quantum and dephased models tied. An exact tensor contraction is an implementation of the same probability model. It does not replace a matched classical learner as a control.
- [V8.8](../QCeNN_V880.md) uses Qwen at inference. In the archived letter run the hybrid gained four correct answers and lost three. Shuffling the quantum question matched 129/350. [The published run](../results/ledger.md#exp-014) has a different hash and a tie at 130/350.
- [V8.9 quantum-first](../QCeNN_V890_QUANTUM_FIRST.md) uses a native vocabulary circuit. Test independent vs linked nibbles, prompt removal, shuffled prompts, prior-only predictions and a capacity-matched classical denoiser. Keep optional teacher distillation confined to training. Proposed controls without ledger rows remain pending.
