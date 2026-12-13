# Architecture atlas

Read each diagram as a data path. Boxes name operations, not wall-clock durations or measured sample sizes. The [comparison matrix](../models/comparison.md) specifies the units of width. Only [experiment records](../results/ledger.md) carry measurements.

## Memory and recurrence

```mermaid
flowchart TD
  A[Classical preprocessing] --> B[Prepare input and environment]
  M[Retained cell state] --> C[Local collision unitary]
  B --> C
  C --> D[Discard environment]
  D --> M
  D --> E[Terminal counts]
  E --> F[Classical decision or abstention]
```

The [recurrent classifier](../RECURRENT_MNIST.md) uses a reduced-density simulator during hybrid training. Resetting memory between steps is a causal control. The [resident index design](../QUANTUM_CORE.md) instead keeps the record index coherent across repeated overlap tests. With conditional success probability $p_i$ in each of $r$ rounds, surviving mass is proportional to $p_i^r$. Conditioning can sharpen discrimination while reducing useful shots. Report both.

## Attention and arithmetic

```mermaid
flowchart TD
  H[Pretrained hidden states] --> Q[Project Q K V on host]
  Q --> B{Intervention}
  B --> A[Native attention reference]
  B --> C[Encoded overlap or integer arithmetic]
  C --> M[Sample and reconstruct declared coordinates]
  M --> R[Retained operator path]
  A --> R
  R --> L[Decoder and vocabulary logits]
```

This is the [measured replacement](../QWEN35_MEASURED.md) boundary. A stateful DeltaNet update has a different dependency graph from softmax. Count affected layers and heads separately. The [V4 reversible circuits](../models/attention/qcoherent-v4.md) keep arithmetic in registers until terminal readout. A classical basis check verifies a reversible mapping only. A reversible accumulator also needs overflow tests, workspace accounting and clean uncomputation.

## Typed decisions

```mermaid
flowchart TD
  X[Request and permitted labels] --> F[Feature and gate preparation]
  T[Teacher distributions during fitting] --> P[Fit parameters offline]
  P --> Q[Decision circuit]
  F --> Q
  Q --> R[Terminal measurement]
  R --> D[Host decodes legal label or abstains]
```

[Laya FastEval](../LAYA_FAST50_LRZ.md) learns a feature map. [Quantum Core](../LAYA_QUANTUM_CORE.md) uses a fixed input encoding. A teacher used to construct training targets must not be counted as a student inference call. Report comparison calls separately.

## V8 masked generation

```mermaid
flowchart TD
  X[Prompt and masked answer] --> A[Bind token and position features]
  A --> C[Position circuit]
  C --> M{Backend}
  M --> E[Exact simulator probabilities]
  M --> S[Aer terminal counts]
  E --> H[Host reveal and refinement schedule]
  S --> H
  H -->|more masks| A
  H -->|complete| D[Decode through EOS or budget]
```

[Sequential denoising](../QCeNN_V860.md), [bounded sentence slots](../QCeNN_V860_Sentences.md) and [full vocabulary V8.7](../QCeNN_V870.md) have different output supports. Selection of exact or measured execution is explicit. Never replace a failed measurement with simulated probabilities.

## V8.8 candidate reranking

```mermaid
flowchart TD
  P[Prompt] --> Q[Qwen3.5 proposes and scores]
  Q --> B[SmolLM2 re-tokenization]
  B --> T[Prompted V8.7 scores]
  B --> U[Blind V8.7 scores]
  T --> D[Bounded score correction]
  U --> D
  Q --> R[Host ranks proposals]
  D --> R
```

The [scorer](../QCeNN_V880.md) can reorder candidates only. Compare against identical Qwen proposals and a shuffled quantum question. The proposal budget limits any possible gain.

## V8.9 hybrid

```mermaid
flowchart TD
  H[SmolLM2 hidden state] --> O[Original MLP]
  H --> I[Classical projection]
  I --> V[RY and CX rounds on 4 or 6 wires]
  V --> P[Z and ZZ expectations then projection]
  O --> B[Weighted mixture]
  P --> B
  B --> D[Decoder and original LM head]
```

[Partial substitution](../QCeNN_V890.md) computes $(1-\alpha) f(x)+\alpha g(x)$. For $\alpha<1$ the original MLP still runs. Measure removal of the branch separately from the native reference and matched classical replacement.

## V8.9 quantum-first circuit

```mermaid
flowchart TD
  I[Host tokenizer and frozen features] --> A[Bind rotations]
  A --> M[8 memory wires in four RY CX cells]
  M --> C[4 conditional context wires]
  C --> D[4 diffusion wires with links]
  M --> Y[Four conditional four-bit trees]
  C --> Y
  D --> Y
  Y --> O[16 terminal output wires]
  O --> T[Host token decode and mask update]
```

[Quantum-first](../QCeNN_V890_QUANTUM_FIRST.md) contains no pretrained decoder at inference. The first output nibble excludes prefix 11, leaving $12\times16^3=49,152$ representable IDs. Later trees in the linked circuit condition on the preceding nibble. A representable token can have zero learned probability. Exact contraction exploits the factorization. The measured path uses one position circuit at a time. Neither establishes coherent whole-answer generation or a speed advantage.
