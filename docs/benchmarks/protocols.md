# Benchmark protocols

The registry routes to existing evaluators. A shared task label does not guarantee identical examples. Treat the runner commit, dataset revision, ordered question hashes, answer mapping, context cap, prompt template, reduction, dtype, checkpoint digest and seed as the protocol identity. Keep a test split frozen through model selection.

## Decision cohorts

| Study | Unit and tasks | Scoring and interpretation |
|---|---|---|
| [Earlier Qwen](../QWEN35_FAST_EVAL.md) | 50 each for MMLU-Pro, PIQA validation and MMMLU German. GPQA-Diamond requires access | Zero-shot letter likelihood. Missing GPQA stays unavailable |
| [Laya FastEval](../LAYA_FAST50_LRZ.md) | 50 each on MMLU-Pro, PIQA, MMMLU-DE, MMLU-Redux-OK, C-Eval and SuperGPQA | Gold decisions after ARC train/validation. 300 paired questions |
| [V6.3.2](../models/qcenn32/qcenn32-v6.3.2-release.md) | 250 test prompts in the published screen | First-step coarse labels. Standard letters have zero eligible items. Numeric and option continuation are separate encodings |
| [V8.8](../QCeNN_V880.md) | Same six task names as Laya plus MMLU-ProX-DE, 50 each | 350 items. Continuation scores mean log probability over answer tokens. Letter scoring uses the assigned answer label. Preserve candidate ordering and prompt context |
| [V8.9 quantum-first](../QCeNN_V890_QUANTUM_FIRST.md) | Per-task option scoring and conditioning controls | Report actual task coverage, invalids, score rule and seed from the run. No pooled V8.8 comparison without matching manifests |

A single decision moves a 50-item task by two percentage points. For paired binary decisions report discordant counts and exact McNemar tests. Cluster repeated fields by case, repeated windows by source and multiple seeds by prompt. The [Laya package evidence](../../packages/qcenn-laya/docs/EXPERIMENTAL_EVIDENCE.md) reports case-bootstrap intervals and a paired p-value of 0.523 for 13 vs 9 discordances. Neither outcome supports a general advantage.

## Recheck V8.8 without inference

```bash
for split in fast50 fast50-letter; do
  bash scripts/v880.sh audit --output "$V880_RUN/$split"
done
```

For the separate compact archive point `--output` to its `continuation` and `letter` directories respectively. The audit reconstructs scores and totals. To launch a new evaluation intentionally, use the [two native commands](../QCeNN_V880.md#fasteval-50) with a prepared cache. Runtime during score replay can include waiting for other jobs.

## Language modeling and generation

Use token-weighted mean negative log likelihood $L=-\sum_i\log p(y_i\mid x_i)/N$ in nats and $\mathrm{PPL}=\exp(L)$. Compare the same eligible positions, tokenization and rolling history. Track top-1 and top-k overlap, teacher KL direction, hidden and logit RMSE, fit and validation losses, held-out causal loss and masked denoising loss independently. An OTHER bucket can dominate accuracy. Report known-target coverage and conditional NLL alongside bucket NLL.

For [V8.5](../QCeNN_V850.md) record beam, stochastic draws, order, reversal, new words and paraphrase separately. For [V8.6](../QCeNN_V860_Sentences.md) and [V8.7](../QCeNN_V870.md), require EOS under the runner's token rule. Keep novel combinations, prompt rewrites, transfer and external open QA distinct. Record wrong answers and budget stops. The [sequential runner](../../scripts/run_qcenn_v860.py) and [quantum-first runner](../../scripts/run_qcenn_v890_quantum.py) provide additional text diagnostics. Preserve the runner's normalization for token F1, repetition, empty response and distinct-word rates. Missing metrics remain unavailable.

A reproduced positive example from the archived V8.7 checkpoint with 256 Aer shots was “The cat is sleeping near the river.” in response to “Write a short sentence about a cat near a river.” An independent user-reported V8.6 run returned “The proton is Austria from a split.” for “why sky is blue?”. This illustrates the difference between withheld template combinations and arbitrary instructions.

## Cost accounting

Report logical width and peak simultaneous wires, compiled depth, gate and CX counts, number of circuits, shots per circuit, accepted/attempted shots and rejection reasons. Record backend, precision, bond truncation and peak host/device memory. A double-complex dense state requires $16\cdot2^q$ bytes before temporaries. MPS depends on entanglement and ordering. Count state loading, classical score combination, compilation, sampling and decoding separately.

Time fitting, cold setup and warmed inference separately. Use emitted tokens divided by elapsed decoding seconds for throughput. Disclose threads, device count, batching, caching and synchronization. Match resource budgets, including failed postselection, before claiming efficiency. [V5.6 precision](../results/precision.svg) uses one prediction per setting and cannot estimate generalization.

## Expanded archived screens

The three QCeNN-24 release summaries also include separate task-level screens. [QSV-X](../models/attention/qsv-x-v1.md), [QFull](../models/attention/qfull-v2.md) and [QMemory](../models/attention/qmemory-v3.md) each report 18 completed tasks and two unavailable tasks. Alongside the seven FastEval names, there are French and Chinese MMLU-ProX, German, Persian and French INCLUDE, German and Chinese Global PIQA, French and Spanish MMMLU, and February and November 2025 HMMT. GPQA and IFEval were unavailable. Use the per-task denominators and original score rules. These panels have different sample counts and task formats from FastEval-50. Their p-values are unadjusted for multiple comparisons.
