# Experimental ledger

[Full numerical records](../../results/summaries/experiments.json) · [Source hashes](../../evidence/manifests/sources.json) · [Evidence rules](../reproducibility/evidence.md)

Rows are individual observations, including interim snapshots and repeated studies. Do not count them as independent replications. Private archive names identify sources retained by their owner.

![V5.6 cost and quality by configuration](precision.svg)

![V8.8 paired scoring](paired.svg)

## exp-001

[mnist-memory](../../docs/models/memory/mnist-memory.md) · Tiny retrieval, validation and test · ten examples each · Aer counts · verified-raw

Test accuracy 20.0% · status unavailable

Source — [evidence/quantum-core-v03/summary.json](../../evidence/quantum-core-v03/summary.json)

## exp-002

[mnist-recurrent](../../docs/models/memory/mnist-recurrent.md) · Hybrid SPSA smoke · mean and SD across two seeds · Aer counts · archived-checksummed

Mean accuracy 12.5% across two seeds · status unavailable

Source — [evidence/recurrent-mnist-smoke/summary.json](../../evidence/recurrent-mnist-smoke/summary.json)

## exp-003

[diffusion-channel](../../docs/models/memory/diffusion-channel.md) · Retired channel · four sequences by step and noise · Aer counts · archived-checksummed

See record · status unavailable

Source — [results/benchmarks/2026-10-25/summary.json](../../results/benchmarks/2026-10-25/summary.json)

## exp-004

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · WikiText test windows · partial · Classical expectation · archived-checksummed

NLL 3.2258 over 8128 tokens · PARTIAL

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json)

## exp-005

[qfull-v2](../../docs/models/attention/qfull-v2.md) · WikiText test windows · partial · Classical expectation · archived-checksummed

NLL 3.3376 over 8128 tokens · PARTIAL

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json)

## exp-006

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · WikiText test windows · partial · Classical expectation · archived-checksummed

NLL 3.3384 over 8128 tokens · PARTIAL

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json)

## exp-007

[qcenn32-v6.3.2-release](../../docs/models/qcenn32/qcenn32-v6.3.2-release.md) · Restricted test buckets including OTHER · Exact student · archived-checksummed

Bucket NLL 2.4064 · QUALITY_PASS

Source — [vtava/QCeNN-LM-v6.3.2/evaluation.json](https://huggingface.co/vtava/QCeNN-LM-v6.3.2/blob/702e46b0cf5405edff4a310dcab855660a826b4f/evaluation.json)

## exp-008

[qcenn32-v6.3.2-release](../../docs/models/qcenn32/qcenn32-v6.3.2-release.md) · Fast evaluation · denominator includes abstentions · Exact first-step · archived-checksummed

Letters eligible 0/250 · COMPLETE_DIAGNOSTIC

Source — [vtava/QCeNN-LM-v6.3.2/fast-eval.json](https://huggingface.co/vtava/QCeNN-LM-v6.3.2/blob/702e46b0cf5405edff4a310dcab855660a826b4f/fast-eval.json)

## exp-009

[laya-quantum-core](../../docs/models/laya/laya-quantum-core.md) · typed-decisions · fixed input embedding, terminal Aer counts, classical decoding · archived-checksummed

40.4% on 250 decisions · COMPLETE_DIAGNOSTIC

Source — [vtava/QCeNN-Laya-Quantum-Core-50/report.json](https://huggingface.co/vtava/QCeNN-Laya-Quantum-Core-50/blob/6a005c8a2bd29be225f1a466b0c74d671d15877f/report.json)

## exp-010

[laya-quantum-core](../../docs/models/laya/laya-quantum-core.md) · ag-news · fixed input embedding, terminal Aer counts, classical decoding · archived-checksummed

38.0% on 50 decisions · COMPLETE_DIAGNOSTIC

Source — [vtava/QCeNN-Laya-Quantum-Core-50/report.json](https://huggingface.co/vtava/QCeNN-Laya-Quantum-Core-50/blob/6a005c8a2bd29be225f1a466b0c74d671d15877f/report.json)

## exp-011

[laya-quantum-core](../../docs/models/laya/laya-quantum-core.md) · emotion · fixed input embedding, terminal Aer counts, classical decoding · archived-checksummed

14.0% on 50 decisions · COMPLETE_DIAGNOSTIC

Source — [vtava/QCeNN-Laya-Quantum-Core-50/report.json](https://huggingface.co/vtava/QCeNN-Laya-Quantum-Core-50/blob/6a005c8a2bd29be225f1a466b0c74d671d15877f/report.json)

## exp-012

[laya-quantum-core](../../docs/models/laya/laya-quantum-core.md) · banking77 · fixed input embedding, terminal Aer counts, classical decoding · archived-checksummed

4.0% on 50 decisions · COMPLETE_DIAGNOSTIC

Source — [vtava/QCeNN-Laya-Quantum-Core-50/report.json](https://huggingface.co/vtava/QCeNN-Laya-Quantum-Core-50/blob/6a005c8a2bd29be225f1a466b0c74d671d15877f/report.json)

## exp-013

[qcenn-v8.8](../../docs/models/generative/qcenn-v8.8.md) · Hub continuation · Qwen + exact reranking · archived-checksummed

qwen 100/350 · hybrid 100/350 · status unavailable

Source — [vtava/QCeNN-V8.8/scores.json](https://huggingface.co/vtava/QCeNN-V8.8/blob/e85607efc956fe06af8e7110fcddd6a8043e38a9/scores.json)

## exp-014

[qcenn-v8.8](../../docs/models/generative/qcenn-v8.8.md) · Hub letter · Qwen + exact reranking · archived-checksummed

qwen 130/350 · hybrid 130/350 · status unavailable

Source — [vtava/QCeNN-V8.8/scores.json](https://huggingface.co/vtava/QCeNN-V8.8/blob/e85607efc956fe06af8e7110fcddd6a8043e38a9/scores.json)

## exp-015

[laya-fast50](../../docs/models/laya/laya-fast50.md) · FastEval · per-task decisions · Measured student and reference controls · archived-checksummed

mmlu-pro 6/50 · piqa 27/50 · mmmlu-de 18/50 · mmlu-redux-ok 7/50 · ceval 8/50 · supergpqa 4/50 · COMPLETE_DIAGNOSTIC

Source — [actions-16441188798](https://github.com/vtavakkoli/QCeNN-QML/actions/runs/48619788400) · `report.json`

## exp-016

[qcenn-laya-v0.6.0](../../docs/models/laya/qcenn-laya-v0.6.0.md) · Pilot 16410877062 · Hybrid pilot · failed

decisions 160, cases 32, gold_accuracy 0.58125 · PILOT_QUALITY_FAILED

Source — [actions-16410877062](https://github.com/vtavakkoli/QCeNN-QML/actions/runs/48554265976) · `report.json`

## exp-017

[qcenn-laya-v0.6.0](../../docs/models/laya/qcenn-laya-v0.6.0.md) · Pilot 16408861946 · Hybrid pilot · failed

decisions 160, cases 32, gold_accuracy 0.63125 · PILOT_QUALITY_FAILED

Source — [actions-16408861946](https://github.com/vtavakkoli/QCeNN-QML/actions/runs/48552473267) · `report.json`

## exp-018

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · O-block128 · Hybrid arithmetic · failed

ΔNLL +0.10317 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v56-final-reports.zip` · `O-block128/report.json`

## exp-019

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · P-block64 · Hybrid arithmetic · failed

ΔNLL -0.00390 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v56-final-reports.zip` · `P-block64/report.json`

## exp-020

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · Q-block256-64k · Hybrid arithmetic · failed

ΔNLL +0.03439 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v56-final-reports.zip` · `Q-block256-64k/report.json`

## exp-021

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · R-rms-stratified · Hybrid arithmetic · failed

ΔNLL +0.01325 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v56-final-reports.zip` · `R-rms-stratified/report.json`

## exp-022

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · S-targeted · Hybrid arithmetic · failed

ΔNLL +0.08113 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v56-final-reports.zip` · `S-targeted/report.json`

## exp-023

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · T-targeted-small · Hybrid arithmetic · failed

ΔNLL +0.00353 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v56-final-reports.zip` · `T-targeted-small/report.json`

## exp-024

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · U-targeted-high · Hybrid arithmetic · failed

ΔNLL +0.04145 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v56-final-reports.zip` · `U-targeted-high/report.json`

## exp-025

[qcenn32-v5.7](../../docs/models/qcenn32/qcenn32-v5.7.md) · A57-projection · Hybrid arithmetic · diagnostic

ΔNLL +0.02283 on 1 predictions · ISOLATION_COMPLETE

Source — `qcenn32-v57-analysis.json` · `A57-projection`

## exp-026

[qcenn32-v5.7](../../docs/models/qcenn32/qcenn32-v5.7.md) · B57-mlp-gates · Hybrid arithmetic · diagnostic

ΔNLL +0.00839 on 1 predictions · ISOLATION_COMPLETE

Source — `qcenn32-v57-analysis.json` · `B57-mlp-gates`

## exp-027

[qcenn32-v5.7](../../docs/models/qcenn32/qcenn32-v5.7.md) · C57-adapter · Hybrid arithmetic · diagnostic

ΔNLL -0.00318 on 1 predictions · ISOLATION_COMPLETE

Source — `qcenn32-v57-analysis.json` · `C57-adapter`

## exp-028

[qcenn32-v5.7](../../docs/models/qcenn32/qcenn32-v5.7.md) · D57-normalization · Hybrid arithmetic · diagnostic

ΔNLL +0.04617 on 1 predictions · ISOLATION_COMPLETE

Source — `qcenn32-v57-analysis.json` · `D57-normalization`

## exp-029

[qcenn32-v5.7](../../docs/models/qcenn32/qcenn32-v5.7.md) · E57-recurrence · Hybrid arithmetic · diagnostic

ΔNLL +0.04036 on 1 predictions · ISOLATION_COMPLETE

Source — `qcenn32-v57-analysis.json` · `E57-recurrence`

## exp-030

[qcenn32-v5.7](../../docs/models/qcenn32/qcenn32-v5.7.md) · F57-U-bound · Hybrid arithmetic · failed

ΔNLL +0.00518 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-analysis.json` · `F57-U-bound`

## exp-031

[qcenn32-v5.7](../../docs/models/qcenn32/qcenn32-v5.7.md) · G57-hybrid · Hybrid arithmetic · failed

ΔNLL -0.08378 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-analysis.json` · `G57-hybrid`

## exp-032

[qcenn32-v5.7](../../docs/models/qcenn32/qcenn32-v5.7.md) · H57-hybrid-bound · Hybrid arithmetic · failed

ΔNLL -0.01114 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-analysis.json` · `H57-hybrid-bound`

## exp-033

[qcenn32-v5.7](../../docs/models/qcenn32/qcenn32-v5.7.md) · I57-hybrid-fused · Hybrid arithmetic · failed

ΔNLL +0.05102 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-analysis.json` · `I57-hybrid-fused`

## exp-034

[qcenn32-v5.8](../../docs/models/qcenn32/qcenn32-v5.8.md) · A58-F-control · Hybrid arithmetic · failed

ΔNLL +0.00518 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v58-analysis.json` · `A58-F-control`

## exp-035

[qcenn32-v5.8](../../docs/models/qcenn32/qcenn32-v5.8.md) · B58-norm-bound · Hybrid arithmetic · failed

ΔNLL -0.01800 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v58-analysis.json` · `B58-norm-bound`

## exp-036

[qcenn32-v5.8](../../docs/models/qcenn32/qcenn32-v5.8.md) · C58-norm-contiguous · Hybrid arithmetic · failed

ΔNLL -0.00470 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v58-analysis.json` · `C58-norm-contiguous`

## exp-037

[qcenn32-v5.8](../../docs/models/qcenn32/qcenn32-v5.8.md) · D58-norm-targets · Hybrid arithmetic · failed

ΔNLL -0.03210 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v58-analysis.json` · `D58-norm-targets`

## exp-038

[qcenn32-v5.8](../../docs/models/qcenn32/qcenn32-v5.8.md) · E58-front-precision · Hybrid arithmetic · failed

ΔNLL -0.03902 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v58-analysis.json` · `E58-front-precision`

## exp-039

[qcenn32-v5.8](../../docs/models/qcenn32/qcenn32-v5.8.md) · F58-state-precision · Hybrid arithmetic · diagnostic

ΔNLL +0.01308 on 1 predictions · DIAGNOSTIC_PASS

Source — `qcenn32-v58-analysis.json` · `F58-state-precision`

## exp-040

[qcenn32-v5.8](../../docs/models/qcenn32/qcenn32-v5.8.md) · G58-combined · Hybrid arithmetic · diagnostic

ΔNLL -0.07301 on 1 predictions · DIAGNOSTIC_PASS

Source — `qcenn32-v58-analysis.json` · `G58-combined`

## exp-041

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · B8-State-windows/H60-full-layer · Hybrid arithmetic · failed

ΔNLL -0.01941 on 12 predictions · QUALITY_FAILED

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-B8-State-windows/H60-full-layer`

## exp-042

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · H60-B8/H60-full-layer · Hybrid arithmetic · diagnostic

ΔNLL -0.01774 on 1 predictions · DIAGNOSTIC_PASS

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-H60-B8/H60-full-layer`

## exp-043

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · H60-Replica/H60-full-layer · Hybrid arithmetic · diagnostic

ΔNLL -0.00513 on 1 predictions · DIAGNOSTIC_PASS

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-H60-Replica/H60-full-layer`

## exp-044

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · H60-State/H60-full-layer · Hybrid arithmetic · diagnostic

ΔNLL -0.02564 on 1 predictions · DIAGNOSTIC_PASS

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-H60-State/H60-full-layer`

## exp-045

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · efficient-final/prefix2/H60-full-layer · Hybrid arithmetic · diagnostic

ΔNLL +0.03379 on 1 predictions · DIAGNOSTIC_PASS

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-efficient-final/prefix2/H60-full-layer`

## exp-046

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · efficient-final/prefix4/H60-full-layer · Hybrid arithmetic · failed

ΔNLL +0.14645 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-efficient-final/prefix4/H60-full-layer`

## exp-047

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · efficient-final/replica/H60-full-layer · Hybrid arithmetic · diagnostic

ΔNLL -0.00744 on 1 predictions · DIAGNOSTIC_PASS

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-efficient-final/replica/H60-full-layer`

## exp-048

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · efficient-windows/H60-full-layer · Hybrid arithmetic · failed

ΔNLL +0.00628 on 12 predictions · QUALITY_FAILED

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-efficient-windows/H60-full-layer`

## exp-049

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · model32/E60-projection · Hybrid arithmetic · diagnostic

ΔNLL +0.10350 on 1 predictions · ISOLATION_COMPLETE

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-model32/E60-projection`

## exp-050

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · model32/F60-mlp · Hybrid arithmetic · diagnostic

ΔNLL -0.02981 on 1 predictions · ISOLATION_COMPLETE

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-model32/F60-mlp`

## exp-051

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · model32/G60-recurrence · Hybrid arithmetic · diagnostic

ΔNLL +0.03934 on 1 predictions · ISOLATION_COMPLETE

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-model32/G60-recurrence`

## exp-052

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · model32/H60-full-layer · Hybrid arithmetic · failed

ΔNLL +0.07642 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-model32/H60-full-layer`

## exp-053

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · projection-b16/E60-projection · Hybrid arithmetic · diagnostic

ΔNLL +0.00298 on 1 predictions · ISOLATION_COMPLETE

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-projection-b16/E60-projection`

## exp-054

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · projection-b8/E60-projection · Hybrid arithmetic · diagnostic

ΔNLL +0.00279 on 1 predictions · ISOLATION_COMPLETE

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-projection-b8/E60-projection`

## exp-055

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · quality-final/replica/H60-full-layer · Hybrid arithmetic · failed

ΔNLL +0.06750 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-quality-final/replica/H60-full-layer`

## exp-056

[qcenn32-v6.0](../../docs/models/qcenn32/qcenn32-v6.0.md) · quality-windows/H60-full-layer · Hybrid arithmetic · failed

ΔNLL -0.00188 on 12 predictions · QUALITY_FAILED

Source — `qcenn32-v60-complete-analysis.json` · `results/qcenn32-v60-quality-windows/H60-full-layer`

## exp-057

[qcenn32-v6.1](../../docs/models/qcenn32/qcenn32-v6.1.md) · Layer agreement gates · Clean and noisy · archived-checksummed

completed_layers 24, clean_agreement_passed 21, noisy_agreement_passed 13 · status unavailable

Source — `qcenn32-v61-final-evaluation.json`

## exp-058

[qcenn32-v6.2.1](../../docs/models/qcenn32/qcenn32-v6.2.1.md) · Guarded final test · Emulation · archived-checksummed

COMPLETE · COMPLETE

Source — `qcenn32-v621-final-report.zip` · `results/qcenn32-v621-full/final-test/report.json`

## exp-059

[qcenn32-v6.3.1](../../docs/models/qcenn32/qcenn32-v6.3.1.md) · qcenn32-v631-basis50 · Compiled slice · archived-checksummed

logical_qubits 50, input_qubits 12, output_qubits 6 · SLICE_BASIS_PASS

Source — `qcenn32-v631-verified.tar.gz` · `results/qcenn32-v631-basis50/report.json`

## exp-060

[qcenn32-v6.3.1](../../docs/models/qcenn32/qcenn32-v6.3.1.md) · qcenn32-v631-aer50 · Compiled slice · archived-checksummed

logical_qubits 50, input_qubits 12, output_qubits 6 · SLICE_AER_PASS

Source — `qcenn32-v631-verified.tar.gz` · `results/qcenn32-v631-aer50/report.json`

## exp-061

[qcenn32-v6.3.1](../../docs/models/qcenn32/qcenn32-v6.3.1.md) · qcenn32-v631-aggressive · Compiled slice · failed

logical_qubits 50, input_qubits 12, output_qubits 6 · BLOCKED_RESOURCE_BUDGET

Source — `qcenn32-v631-verified.tar.gz` · `results/qcenn32-v631-aggressive/report.json`

## exp-062

[qcenn-v6.8](../../docs/models/language/qcenn-v6.8.md) · Generation collapse check · Generation · archived-checksummed

unique 6, alphabetic 8, draws_per_step 1024 · status unavailable

Source — `QCeNN-v6.8-Definitions.zip` · `qcenn-v68/generation-check.json`

## exp-063

[qcenn-v7.0](../../docs/models/language/qcenn-v7.0.md) · Definition probe · Prompt retrieval · archived-checksummed

known_matches 7, known_total 8, unseen_repeating_known 7 · status unavailable

Source — `QCeNN-V700.zip` · `QCeNN-V700/evidence/held-out.json`

## exp-064

[qcenn-v7.1](../../docs/models/language/qcenn-v7.1.md) · Single generation trace · Aer · archived-checksummed

steps 15 · status unavailable

Source — `QCeNN-V710.zip` · `QCeNN-V710/definitions/generation-aer.json`

## exp-065

[qcenn-v7.2](../../docs/models/language/qcenn-v7.2.md) · Validation fidelity · Hybrid · archived-checksummed

fitted_tokens 6144, delta_nll 0.034128 · status unavailable

Source — `QCeNN-V720.zip` · `QCeNN-V720/report.json`

## exp-066

[qcenn-v8.0](../../docs/models/generative/qcenn-v8.0.md) · Mean answer token likelihood · Exact · archived-checksummed

52.00% (26/50) · status unavailable

Source — `QCeNN-V800-Definitions.zip` · `v800-definitions/fast50-piqa.json`

## exp-067

[qcenn-v8.3](../../docs/models/generative/qcenn-v8.3.md) · Selected archive model · Held out · archived-checksummed

generation_count 32, token_exact_matches 26, exact_matches 26 · status unavailable

Source — `QCeNN-V830-Composition.zip` · `V830/model/heldout.json`

## exp-068

[qcenn-v8.3](../../docs/models/generative/qcenn-v8.3.md) · Separate LRZ transcript · held-out exact rates · Selected trial rates · user-reported

ar-q4-s820 0.46875, ar-q8-s820 0.65625, diffusion-q4-s820 0.625 · status unavailable

Source — `User transcript V830`

## exp-069

[qcenn-v8.5](../../docs/models/generative/qcenn-v8.5.md) · Held-out exact gate · no-copy · Composition · failed

ar-q4-s821 18.8%, diffusion-q4-s820 15.6% · QUALITY_FAILED

Source — `QCeNN-V850-Composition.zip` · `V850/no-copy/report.json`

## exp-070

[qcenn-v8.5](../../docs/models/generative/qcenn-v8.5.md) · Held-out exact gate · comparison · Composition · diagnostic

ar-q4-s821 100.0%, ar-q8-s820 100.0%, diffusion-q4-s821 100.0%, diffusion-q8-s820 100.0% · COMPLETE_DIAGNOSTIC

Source — `QCeNN-V850-Composition.zip` · `V850/comparison/report.json`

## exp-071

[qcenn-v8.5](../../docs/models/generative/qcenn-v8.5.md) · ar-q4-s821 · Composition · archived-checksummed

beam 256/256 · paraphrase 15/32 · status unavailable

Source — `QCeNN-V850-Composition.zip` · `V850/comparison/reliability.json`

## exp-072

[qcenn-v8.5](../../docs/models/generative/qcenn-v8.5.md) · ar-q8-s820 · Composition · archived-checksummed

beam 256/256 · paraphrase 16/32 · status unavailable

Source — `QCeNN-V850-Composition.zip` · `V850/comparison/reliability.json`

## exp-073

[qcenn-v8.5](../../docs/models/generative/qcenn-v8.5.md) · diffusion-q4-s821 · Composition · archived-checksummed

beam 256/256 · paraphrase 11/32 · status unavailable

Source — `QCeNN-V850-Composition.zip` · `V850/comparison/reliability.json`

## exp-074

[qcenn-v8.5](../../docs/models/generative/qcenn-v8.5.md) · diffusion-q8-s820 · Composition · archived-checksummed

beam 256/256 · paraphrase 16/32 · status unavailable

Source — `QCeNN-V850-Composition.zip` · `V850/comparison/reliability.json`

## exp-075

[qcenn-v8.6-sentences](../../docs/models/generative/qcenn-v8.6-sentences.md) · Sentence slots · 1 shots · Aer · archived-checksummed

novel 39/48, rephrased 41/45, transfer 20/48 · COMPLETE_DIAGNOSTIC

Source — `QCeNN-V860-Sentences.zip` · `v860-sentences/model/aer-1.json`

## exp-076

[qcenn-v8.6-sentences](../../docs/models/generative/qcenn-v8.6-sentences.md) · Sentence slots · 256 shots · Aer · archived-checksummed

novel 46/48, rephrased 45/45, transfer 46/48 · COMPLETE_DIAGNOSTIC

Source — `QCeNN-V860-Sentences.zip` · `v860-sentences/model/aer-256.json`

## exp-077

[qcenn-v8.7](../../docs/models/generative/qcenn-v8.7.md) · dephased-s870 · Mode decoding · archived-checksummed

novel 33/48, rephrased 38/45, transfer 28/48, dolly 0/64 · status unavailable

Source — `QCeNN-V870-32Q.zip` · `v870-32q/study/dephased-s870/evaluation.json`

## exp-078

[qcenn-v8.7](../../docs/models/generative/qcenn-v8.7.md) · dephased-s871 · Mode decoding · archived-checksummed

novel 30/48, rephrased 43/45, transfer 33/48, dolly 0/64 · status unavailable

Source — `QCeNN-V870-32Q.zip` · `v870-32q/study/dephased-s871/evaluation.json`

## exp-079

[qcenn-v8.7](../../docs/models/generative/qcenn-v8.7.md) · dephased-s872 · Mode decoding · archived-checksummed

novel 31/48, rephrased 44/45, transfer 35/48, dolly 0/64 · status unavailable

Source — `QCeNN-V870-32Q.zip` · `v870-32q/study/dephased-s872/evaluation.json`

## exp-080

[qcenn-v8.7](../../docs/models/generative/qcenn-v8.7.md) · direct-s870 · Mode decoding · archived-checksummed

novel 28/48, rephrased 33/45, transfer 28/48, dolly 0/64 · status unavailable

Source — `QCeNN-V870-32Q.zip` · `v870-32q/study/direct-s870/evaluation.json`

## exp-081

[qcenn-v8.7](../../docs/models/generative/qcenn-v8.7.md) · direct-s871 · Mode decoding · archived-checksummed

novel 29/48, rephrased 34/45, transfer 30/48, dolly 0/64 · status unavailable

Source — `QCeNN-V870-32Q.zip` · `v870-32q/study/direct-s871/evaluation.json`

## exp-082

[qcenn-v8.7](../../docs/models/generative/qcenn-v8.7.md) · direct-s872 · Mode decoding · archived-checksummed

novel 28/48, rephrased 35/45, transfer 31/48, dolly 0/64 · status unavailable

Source — `QCeNN-V870-32Q.zip` · `v870-32q/study/direct-s872/evaluation.json`

## exp-083

[qcenn-v8.7](../../docs/models/generative/qcenn-v8.7.md) · quantum-s870 · Mode decoding · archived-checksummed

novel 33/48, rephrased 42/45, transfer 32/48, dolly 0/64 · status unavailable

Source — `QCeNN-V870-32Q.zip` · `v870-32q/study/quantum-s870/evaluation.json`

## exp-084

[qcenn-v8.7](../../docs/models/generative/qcenn-v8.7.md) · quantum-s871 · Mode decoding · archived-checksummed

novel 31/48, rephrased 42/45, transfer 31/48, dolly 0/64 · status unavailable

Source — `QCeNN-V870-32Q.zip` · `v870-32q/study/quantum-s871/evaluation.json`

## exp-085

[qcenn-v8.7](../../docs/models/generative/qcenn-v8.7.md) · quantum-s872 · Mode decoding · archived-checksummed

novel 32/48, rephrased 42/45, transfer 36/48, dolly 0/64 · status unavailable

Source — `QCeNN-V870-32Q.zip` · `v870-32q/study/quantum-s872/evaluation.json`

## exp-086

[qcenn-v8.7](../../docs/models/generative/qcenn-v8.7.md) · Operator parity · Aer simulator · archived-checksummed

max TV 9.67e-11 over 21 checks · PASSED

Source — `QCeNN-V870-32Q.zip` · `v870-32q/model/verify.json`

## exp-087

[qcenn-v8.8](../../docs/models/generative/qcenn-v8.8.md) · Archive continuation · Qwen + exact reranking · archived-checksummed

qwen 100/350 · hybrid 100/350 · COMPLETE

Source — `QCeNN-V880-FastEval50.zip` · `v880-evidence/continuation/report.json`

## exp-088

[qcenn-v8.8](../../docs/models/generative/qcenn-v8.8.md) · Archive letter · Qwen + exact reranking · archived-checksummed

qwen 128/350 · hybrid 129/350 · COMPLETE

Source — `QCeNN-V880-FastEval50.zip` · `v880-evidence/letter/report.json`

## exp-089

[quantum-attention](../../docs/models/attention/quantum-attention.md) · Two postselection checks · Aer counts · verified-raw

See record · status unavailable

Source — [evidence/quantum-core-v03/summary.json](../../evidence/quantum-core-v03/summary.json)

## exp-090

[smol-memory](../../docs/models/memory/smol-memory.md) · Two-token corpus trace · Aer counts · verified-raw

order 1, amplify 1 · status unavailable

Source — [evidence/quantum-core-v03/summary.json](../../evidence/quantum-core-v03/summary.json)

## exp-091

[diffusion-qrom](../../docs/models/memory/diffusion-qrom.md) · Retired matched replacement · Aer counts · verified-raw

training_records 48, heldout_records 16, unique_evaluation_contexts 4 · status unavailable

Source — [evidence/quantum-core-v03/summary.json](../../evidence/quantum-core-v03/summary.json)

## exp-092

[qwen-attention](../../docs/models/attention/qwen-attention.md) · Six full-attention layers with classical values · Aer counts · historical

predictions 3, delta_nll 0.54159, context 4 · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md#L158](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md#L158)

## exp-093

[qcoherent-v4](../../docs/models/attention/qcoherent-v4.md) · Reversible basis · 15958232878 · Basis verification · archived-checksummed

cases 4, distinct_output_sequences 3 · COMPLETE

Source — [actions-15958232878](https://github.com/vtavakkoli/QCeNN-QML/actions/runs/47581353738) · `research-results.zip/report.json`

## exp-094

[qcoherent-v4](../../docs/models/attention/qcoherent-v4.md) · Reversible basis · 15958586919 · Basis verification · archived-checksummed

cases 4, distinct_output_sequences 3 · COMPLETE

Source — [actions-15958586919](https://github.com/vtavakkoli/QCeNN-QML/actions/runs/47581478900) · `research-results.zip/report.json`

## exp-095

[qcoherent-v4](../../docs/models/attention/qcoherent-v4.md) · Reversible basis · 15958667071 · Basis verification · archived-checksummed

cases 4, distinct_output_sequences 3 · COMPLETE

Source — [actions-15958667071](https://github.com/vtavakkoli/QCeNN-QML/actions/runs/47581349964) · `research-results.zip/report.json`

## exp-096

[qcoherent-v4](../../docs/models/attention/qcoherent-v4.md) · Reversible basis · 15959372230 · Basis verification · archived-checksummed

cases 4, distinct_output_sequences 3 · COMPLETE

Source — [actions-15959372230](https://github.com/vtavakkoli/QCeNN-QML/actions/runs/47583591357) · `research-results.zip/report.json`

## exp-097

[qcoherent-v4](../../docs/models/attention/qcoherent-v4.md) · Reversible basis · 15959406226 · Basis verification · archived-checksummed

cases 4, distinct_output_sequences 3 · COMPLETE

Source — [actions-15959406226](https://github.com/vtavakkoli/QCeNN-QML/actions/runs/47583028369) · `research-results.zip/report.json`

## exp-098

[qcoherent-v4](../../docs/models/attention/qcoherent-v4.md) · Reversible basis · 15959576969 · Basis verification · archived-checksummed

cases 4, distinct_output_sequences 3 · COMPLETE

Source — [actions-15959576969](https://github.com/vtavakkoli/QCeNN-QML/actions/runs/47583433944) · `research-results.zip/report.json`

## exp-099

[qcoherent-v4](../../docs/models/attention/qcoherent-v4.md) · Reversible basis · 15959870353 · Basis verification · archived-checksummed

cases 4, distinct_output_sequences 3 · COMPLETE

Source — [actions-15959870353](https://github.com/vtavakkoli/QCeNN-QML/actions/runs/47583228213) · `research-results.zip/report.json`

## exp-100

[qcenn-24-extended](../../docs/models/attention/qcenn-24-extended.md) · qcenn24-delta-state-l0 · Measured operator · archived-checksummed

logit_rmse 0.056005, top1_agreement 1, measured_seconds 87.166 · COMPLETE

Source — `qcenn24-delta-state-l0.zip` · `report.json`

## exp-101

[qcenn-24-extended](../../docs/models/attention/qcenn-24-extended.md) · qcenn24-lm-head128 · Measured operator · archived-checksummed

logit_rmse 0.30435, top1_agreement 1, measured_seconds 349.67 · COMPLETE

Source — `qcenn24-lm-head128.zip` · `report.json`

## exp-102

[qcenn-24-extended](../../docs/models/attention/qcenn-24-extended.md) · qcenn24-norm-l3 · Measured operator · archived-checksummed

logit_rmse 0.11067, top1_agreement 1, measured_seconds 2.2655 · COMPLETE

Source — `qcenn24-norm-l3.zip` · `report.json`

## exp-103

[qcenn-24-extended](../../docs/models/attention/qcenn-24-extended.md) · qcenn24-mlp-l3 · Measured operator · failed

FAILED · FAILED

Source — `qcenn24-mlp-l3.zip` · `report.json`

## exp-104

[qcenn32-v5.1](../../docs/models/qcenn32/qcenn32-v5.1.md) · qcenn32-v52-allheads · Sampled coordinates · archived-checksummed

injected_sampled_coordinates 6144, top1_agreement 1, relative_logit_rmse 0.016516 · SIMULATION_PASS

Source — `qcenn32-v52-allheads.zip` · `report.json`

## exp-105

[qcenn32-v5.1](../../docs/models/qcenn32/qcenn32-v5.1.md) · qcenn32-v52-context32 · Sampled coordinates · archived-checksummed

injected_sampled_coordinates 4096, top1_agreement 1, relative_logit_rmse 0.033947 · SIMULATION_PASS

Source — `qcenn32-v52-context32.zip` · `report.json`

## exp-106

[qcenn32-v5.1](../../docs/models/qcenn32/qcenn32-v5.1.md) · qcenn32-v52-context8 · Sampled coordinates · archived-checksummed

injected_sampled_coordinates 1024, top1_agreement 1, relative_logit_rmse 0.023948 · SIMULATION_PASS

Source — `qcenn32-v52-context8.zip` · `report.json`

## exp-107

[qcenn32-v5.1](../../docs/models/qcenn32/qcenn32-v5.1.md) · qcenn32-v52-snapshot-lowshots · Sampled coordinates · archived-checksummed

injected_sampled_coordinates 384, top1_agreement 1, relative_logit_rmse 0.015462 · SIMULATION_PASS

Source — `qcenn32-v52-snapshot-lowshots.zip` · `report.json`

## exp-108

[qcenn32-v5.1](../../docs/models/qcenn32/qcenn32-v5.1.md) · qcenn32-v52-snapshot-measured · Sampled coordinates · archived-checksummed

injected_sampled_coordinates 384, top1_agreement 1, relative_logit_rmse 0.012938 · SIMULATION_PASS

Source — `qcenn32-v52-snapshot-measured.zip` · `report.json`

## exp-109

[qcenn32-v5.4](../../docs/models/qcenn32/qcenn32-v5.4.md) · qcenn32-v54-K-main-full · Hybrid arithmetic · failed

ΔNLL +6.74506 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v54-K-main-full/report.json`

## exp-110

[qcenn32-v5.5](../../docs/models/qcenn32/qcenn32-v5.5.md) · D-layer0-dyadic · Hybrid arithmetic · failed

ΔNLL +0.52076 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v55-fixed/D-layer0-dyadic/report.json`

## exp-111

[qcenn32-v5.5](../../docs/models/qcenn32/qcenn32-v5.5.md) · D-layer0-local-only · Hybrid arithmetic · failed

ΔNLL +1.15201 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v55-fixed/D-layer0-local-only/report.json`

## exp-112

[qcenn32-v5.5](../../docs/models/qcenn32/qcenn32-v5.5.md) · E-prefix4-dyadic · Hybrid arithmetic · failed

ΔNLL +1.98154 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v55-fixed/E-prefix4-dyadic/report.json`

## exp-113

[qcenn32-v5.5](../../docs/models/qcenn32/qcenn32-v5.5.md) · H-joint · Hybrid arithmetic · failed

ΔNLL +0.00233 on 112 predictions · QUALITY_FAILED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v55-fixed/H-joint/report.json`

## exp-114

[qcenn32-v5.5](../../docs/models/qcenn32/qcenn32-v5.5.md) · J-uniform16k · Hybrid arithmetic · failed

ΔNLL +0.34531 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v55-rescue/J-uniform16k/report.json`

## exp-115

[qcenn32-v5.5](../../docs/models/qcenn32/qcenn32-v5.5.md) · K-dense64k · Hybrid arithmetic · failed

ΔNLL +0.10744 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v55-rescue/K-dense64k/report.json`

## exp-116

[qcenn32-v5.5](../../docs/models/qcenn32/qcenn32-v5.5.md) · L-block256 · Hybrid arithmetic · failed

ΔNLL +0.16610 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v55-rescue/L-block256/report.json`

## exp-117

[qcenn32-v5.5](../../docs/models/qcenn32/qcenn32-v5.5.md) · M-block256-uniform16k · Hybrid arithmetic · diagnostic

ΔNLL -0.00082 on 1 predictions · DIAGNOSTIC_PASS

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v55-rescue/M-block256-uniform16k/report.json`

## exp-118

[qcenn32-v5.5](../../docs/models/qcenn32/qcenn32-v5.5.md) · N-uniform64k · Hybrid arithmetic · failed

ΔNLL -0.01930 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v55-rescue/N-uniform64k/report.json`

## exp-119

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · O-block128 · Hybrid arithmetic · failed

ΔNLL +0.10317 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v56-prefix1/O-block128/report.json`

## exp-120

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · P-block64 · Hybrid arithmetic · failed

ΔNLL -0.00390 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v56-prefix1/P-block64/report.json`

## exp-121

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · Q-block256-64k · Hybrid arithmetic · failed

ΔNLL +0.03439 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v56-prefix1/Q-block256-64k/report.json`

## exp-122

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · R-rms-stratified · Hybrid arithmetic · failed

ΔNLL +0.01325 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v56-prefix1/R-rms-stratified/report.json`

## exp-123

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · S-targeted · Hybrid arithmetic · failed

ΔNLL +0.08113 on 1 predictions · QUALITY_FAILED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v56-prefix1/S-targeted/report.json`

## exp-124

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · T-targeted-small · Hybrid arithmetic · pending

RUNNING · RUNNING

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v56-prefix1/T-targeted-small/report.json`

## exp-125

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · U-targeted-high · Hybrid arithmetic · pending

RUNNING · RUNNING

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v56-prefix1/U-targeted-high/report.json`

## exp-126

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · O-block128 · Hybrid arithmetic · pending

PLANNED · PLANNED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v56-prefix1/plans/O-block128/report.json`

## exp-127

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · P-block64 · Hybrid arithmetic · pending

PLANNED · PLANNED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v56-prefix1/plans/P-block64/report.json`

## exp-128

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · Q-block256-64k · Hybrid arithmetic · pending

PLANNED · PLANNED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v56-prefix1/plans/Q-block256-64k/report.json`

## exp-129

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · R-rms-stratified · Hybrid arithmetic · pending

PLANNED · PLANNED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v56-prefix1/plans/R-rms-stratified/report.json`

## exp-130

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · S-targeted · Hybrid arithmetic · pending

PLANNED · PLANNED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v56-prefix1/plans/S-targeted/report.json`

## exp-131

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · T-targeted-small · Hybrid arithmetic · pending

PLANNED · PLANNED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v56-prefix1/plans/T-targeted-small/report.json`

## exp-132

[qcenn32-v5.6](../../docs/models/qcenn32/qcenn32-v5.6.md) · U-targeted-high · Hybrid arithmetic · pending

PLANNED · PLANNED

Source — `qcenn32-v57-development-input.zip` · `qcenn32-v56-prefix1/plans/U-targeted-high/report.json`

## exp-133

[qcenn32-v5.2](../../docs/models/qcenn32/qcenn32-v5.2.md) · qcenn32-v52-train · Training diagnostic · archived-checksummed

COMPLETE · COMPLETE

Source — `qcenn32-v52-train.zip` · `report.json`

## exp-134

[qcenn32-v5.2](../../docs/models/qcenn32/qcenn32-v5.2.md) · qcenn32-v52-train-long · Training diagnostic · archived-checksummed

COMPLETE · COMPLETE

Source — `qcenn32-v52-train-long.zip` · `report.json`

## exp-135

[qcenn32-v5.3](../../docs/models/qcenn32/qcenn32-v5.3.md) · K plan only · Resource estimate · theoretical

circuits 6.3051e+06, shots 2.5826e+10, circuits_per_window 6.3051e+06 · PLANNED

Source — `qcenn32-v53-K-plan.zip` · `report.json`

## exp-136

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Memory conversion · Sampled memory · archived-checksummed

readouts 12, rmse 0.00018059, mae 0.00015608 · COMPLETE

Source — `qcenn24-qmemory-v3.zip` · `memory-v2-conversion/report.json`

## exp-137

[qcenn-1](../../docs/models/attention/qcenn-1.md) · Reported LRZ WikiText-2 test · Classical expectation · historical

delta_nll 0.01062, perplexity 43.797, agreement 0.9398 · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md#L128-L153](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md#L128-L153)

## exp-138

[qcenn-4](../../docs/models/attention/qcenn-4.md) · Reported LRZ WikiText-2 test · Classical expectation · historical

delta_nll 0.09619, perplexity 47.709, agreement 0.825 · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md#L128-L153](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md#L128-L153)

## exp-139

[qcenn-6](../../docs/models/attention/qcenn-6.md) · Reported LRZ WikiText-2 test · Classical expectation · historical

delta_nll 0.23499, perplexity 54.813, agreement 0.7398 · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md#L128-L153](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md#L128-L153)

## exp-140

[qcenn-6-calibrated](../../docs/models/attention/qcenn-6-calibrated.md) · Reported LRZ WikiText-2 test · Classical expectation · historical

delta_nll 0.20124, perplexity 52.993, agreement 0.7523 · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md#L128-L153](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md#L128-L153)

## exp-141

[qcenn-6](../../docs/models/attention/qcenn-6.md) · Historical letter screen · Letter likelihood · historical

n_per_task 50, mmlu_pro 0.14, piqa 0.52 · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md#L128-L153](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md#L128-L153)

## exp-142

[qcenn-6-calibrated](../../docs/models/attention/qcenn-6-calibrated.md) · Historical letter screen · Letter likelihood · historical

n_per_task 50, mmlu_pro 0.14, piqa 0.52 · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md#L128-L153](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md#L128-L153)

## exp-143

[qcenn-v8.5](../../docs/models/generative/qcenn-v8.5.md) · ar-q4-s820 · Composition · user-reported

beam 256/256 · paraphrase 16/32 · status unavailable

Source — `User transcript V850`

## exp-144

[qcenn-v8.5](../../docs/models/generative/qcenn-v8.5.md) · ar-q8-s821 · Composition · user-reported

beam 256/256 · paraphrase 0/32 · status unavailable

Source — `User transcript V850`

## exp-145

[qcenn-v8.5](../../docs/models/generative/qcenn-v8.5.md) · diffusion-q4-s821 · Composition · user-reported

beam 256/256 · paraphrase 11/32 · status unavailable

Source — `User transcript V850`

## exp-146

[qcenn-v8.5](../../docs/models/generative/qcenn-v8.5.md) · diffusion-q8-s820 · Composition · user-reported

beam 256/256 · paraphrase 16/32 · status unavailable

Source — `User transcript V850`

## exp-147

[qcenn-v8.7](../../docs/models/generative/qcenn-v8.7.md) · Separate LRZ parity check · Operator verification · user-reported

max TV 1.34e-10 over 21 checks · status unavailable

Source — `User transcript V870`

## exp-148

[smol-feasibility](../../docs/models/attention/smol-feasibility.md) · Explicit weight-bit encoding only · Shape estimate · theoretical

parameters_from_shapes 1.3452e+08, weight_bits 16, chosen_basis_encoding_weight_qubits 2.1522e+09 · status unavailable

Source — [evidence/quantum-core-v03/summary.json](../../evidence/quantum-core-v03/summary.json)

## exp-149

[qcenn-v8.0](../../docs/models/generative/qcenn-v8.0.md) · Definitions · short training · Exact · historical

steps 512, validation_nll 0.107, mean_reference_probability 0.242 · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V800.md](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V800.md)

## exp-150

[qcenn-v8.0](../../docs/models/generative/qcenn-v8.0.md) · Definitions · cosine decay · Exact · historical

steps 2048, validation_nll 0.06, mean_reference_probability 0.382 · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V800.md](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V800.md)

## exp-151

[qcenn-v8.0](../../docs/models/generative/qcenn-v8.0.md) · Qubit definition · 4096 shots per position · Aer · historical

depth_min 17130, depth_max 20991, compile_seconds_approx 4.2 · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V800.md](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V800.md)

## exp-152

[qcenn-v8.1](../../docs/models/generative/qcenn-v8.1.md) · Ordered pairs pilot · Held-out · historical

n 8, diffusion_q4 4, diffusion_q8 0 · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V820.md](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V820.md)

## exp-153

[qcenn-v8.3](../../docs/models/generative/qcenn-v8.3.md) · Standard · Beam 16 · historical

n 32, ar_820 15, ar_821 16 · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V830.md](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V830.md)

## exp-154

[qcenn-v8.3](../../docs/models/generative/qcenn-v8.3.md) · Leading space · Beam 16 · historical

n 32, ar_820 17, ar_821 15 · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V830.md](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V830.md)

## exp-155

[qcenn-v8.3](../../docs/models/generative/qcenn-v8.3.md) · Same 32 prompts across schedules · Repeated decoding · historical

beam_ar 136, beam_diffusion 183, beam_total 256 · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V830.md](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V830.md)

## exp-156

[qcenn-v8.4](../../docs/models/generative/qcenn-v8.4.md) · Dolly pilot · Beam and Aer · historical

Incoherent generations and accuracy close to question-blind control. · status unavailable

Source — [https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V860.md](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/docs/QCeNN_V860.md)

## exp-157

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · mmlu-pro · Classical expectation · archived-checksummed

native 14/100 · final 13/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/mmlu-pro`

## exp-158

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · piqa · Classical expectation · archived-checksummed

native 67/100 · final 60/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/piqa`

## exp-159

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · mmmlu-de · Classical expectation · archived-checksummed

native 30/100 · final 24/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/mmmlu-de`

## exp-160

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · mmlu-redux-ok · Classical expectation · archived-checksummed

native 39/100 · final 39/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/mmlu-redux-ok`

## exp-161

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · ceval · Classical expectation · archived-checksummed

native 27/100 · final 32/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/ceval`

## exp-162

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · supergpqa · Classical expectation · archived-checksummed

native 17/100 · final 12/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/supergpqa`

## exp-163

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · mmlu-prox-de · Classical expectation · archived-checksummed

native 19/100 · final 21/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/mmlu-prox-de`

## exp-164

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · mmlu-prox-fr · Classical expectation · archived-checksummed

native 19/100 · final 13/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/mmlu-prox-fr`

## exp-165

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · mmlu-prox-zh · Classical expectation · archived-checksummed

native 24/100 · final 18/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/mmlu-prox-zh`

## exp-166

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · include-de · Classical expectation · archived-checksummed

native 24/89 · final 22/89 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/include-de`

## exp-167

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · include-fa · Classical expectation · archived-checksummed

native 30/100 · final 30/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/include-fa`

## exp-168

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · include-fr · Classical expectation · archived-checksummed

native 34/100 · final 27/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/include-fr`

## exp-169

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · global-piqa-de · Classical expectation · archived-checksummed

native 28/100 · final 21/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/global-piqa-de`

## exp-170

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · global-piqa-zh · Classical expectation · archived-checksummed

native 32/100 · final 26/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/global-piqa-zh`

## exp-171

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · mmmlu-fr · Classical expectation · archived-checksummed

native 29/100 · final 28/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/mmmlu-fr`

## exp-172

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · mmmlu-es · Classical expectation · archived-checksummed

native 36/100 · final 29/100 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/mmmlu-es`

## exp-173

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · gpqa · Classical expectation · archived-checksummed

UNAVAILABLE · UNAVAILABLE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/gpqa`

## exp-174

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · hmmt-feb25 · Classical expectation · archived-checksummed

native 0/30 · final 0/30 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/hmmt-feb25`

## exp-175

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · hmmt-nov25 · Classical expectation · archived-checksummed

native 0/30 · final 0/30 · COMPLETE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/hmmt-nov25`

## exp-176

[qsv-x-v1](../../docs/models/attention/qsv-x-v1.md) · Hub task · ifeval · Classical expectation · archived-checksummed

UNAVAILABLE · UNAVAILABLE

Source — [vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QSV-X-Qwen3.5-0.8B-V1/blob/749a25d34564e2270eea1a37f53d03f5be88bb8d/evaluation-summary.json) · `tasks/ifeval`

## exp-177

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · mmlu-pro · Classical expectation · archived-checksummed

native 14/100 · final 11/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/mmlu-pro`

## exp-178

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · piqa · Classical expectation · archived-checksummed

native 67/100 · final 62/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/piqa`

## exp-179

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · mmmlu-de · Classical expectation · archived-checksummed

native 30/100 · final 32/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/mmmlu-de`

## exp-180

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · mmlu-redux-ok · Classical expectation · archived-checksummed

native 39/100 · final 32/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/mmlu-redux-ok`

## exp-181

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · ceval · Classical expectation · archived-checksummed

native 27/100 · final 29/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/ceval`

## exp-182

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · supergpqa · Classical expectation · archived-checksummed

native 17/100 · final 7/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/supergpqa`

## exp-183

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · mmlu-prox-de · Classical expectation · archived-checksummed

native 19/100 · final 21/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/mmlu-prox-de`

## exp-184

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · mmlu-prox-fr · Classical expectation · archived-checksummed

native 19/100 · final 17/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/mmlu-prox-fr`

## exp-185

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · mmlu-prox-zh · Classical expectation · archived-checksummed

native 24/100 · final 19/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/mmlu-prox-zh`

## exp-186

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · include-de · Classical expectation · archived-checksummed

native 24/89 · final 20/89 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/include-de`

## exp-187

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · include-fa · Classical expectation · archived-checksummed

native 30/100 · final 37/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/include-fa`

## exp-188

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · include-fr · Classical expectation · archived-checksummed

native 34/100 · final 24/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/include-fr`

## exp-189

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · global-piqa-de · Classical expectation · archived-checksummed

native 28/100 · final 24/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/global-piqa-de`

## exp-190

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · global-piqa-zh · Classical expectation · archived-checksummed

native 32/100 · final 28/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/global-piqa-zh`

## exp-191

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · mmmlu-fr · Classical expectation · archived-checksummed

native 29/100 · final 30/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/mmmlu-fr`

## exp-192

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · mmmlu-es · Classical expectation · archived-checksummed

native 36/100 · final 34/100 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/mmmlu-es`

## exp-193

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · gpqa · Classical expectation · archived-checksummed

UNAVAILABLE · UNAVAILABLE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/gpqa`

## exp-194

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · hmmt-feb25 · Classical expectation · archived-checksummed

native 0/30 · final 0/30 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/hmmt-feb25`

## exp-195

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · hmmt-nov25 · Classical expectation · archived-checksummed

native 0/30 · final 0/30 · COMPLETE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/hmmt-nov25`

## exp-196

[qfull-v2](../../docs/models/attention/qfull-v2.md) · Hub task · ifeval · Classical expectation · archived-checksummed

UNAVAILABLE · UNAVAILABLE

Source — [vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QFull-Qwen3.5-0.8B-V2/blob/d94b6035af9c84f08f96fe362f22090db872f31d/evaluation-summary.json) · `tasks/ifeval`

## exp-197

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · mmlu-pro · Classical expectation · archived-checksummed

native 14/100 · final 12/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/mmlu-pro`

## exp-198

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · piqa · Classical expectation · archived-checksummed

native 67/100 · final 61/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/piqa`

## exp-199

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · mmmlu-de · Classical expectation · archived-checksummed

native 30/100 · final 30/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/mmmlu-de`

## exp-200

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · mmlu-redux-ok · Classical expectation · archived-checksummed

native 39/100 · final 38/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/mmlu-redux-ok`

## exp-201

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · ceval · Classical expectation · archived-checksummed

native 27/100 · final 30/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/ceval`

## exp-202

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · supergpqa · Classical expectation · archived-checksummed

native 17/100 · final 11/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/supergpqa`

## exp-203

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · mmlu-prox-de · Classical expectation · archived-checksummed

native 19/100 · final 21/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/mmlu-prox-de`

## exp-204

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · mmlu-prox-fr · Classical expectation · archived-checksummed

native 19/100 · final 13/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/mmlu-prox-fr`

## exp-205

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · mmlu-prox-zh · Classical expectation · archived-checksummed

native 24/100 · final 19/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/mmlu-prox-zh`

## exp-206

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · include-de · Classical expectation · archived-checksummed

native 24/89 · final 21/89 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/include-de`

## exp-207

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · include-fa · Classical expectation · archived-checksummed

native 30/100 · final 38/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/include-fa`

## exp-208

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · include-fr · Classical expectation · archived-checksummed

native 34/100 · final 28/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/include-fr`

## exp-209

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · global-piqa-de · Classical expectation · archived-checksummed

native 28/100 · final 21/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/global-piqa-de`

## exp-210

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · global-piqa-zh · Classical expectation · archived-checksummed

native 32/100 · final 31/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/global-piqa-zh`

## exp-211

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · mmmlu-fr · Classical expectation · archived-checksummed

native 29/100 · final 33/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/mmmlu-fr`

## exp-212

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · mmmlu-es · Classical expectation · archived-checksummed

native 36/100 · final 31/100 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/mmmlu-es`

## exp-213

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · gpqa · Classical expectation · archived-checksummed

UNAVAILABLE · UNAVAILABLE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/gpqa`

## exp-214

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · hmmt-feb25 · Classical expectation · archived-checksummed

native 0/30 · final 0/30 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/hmmt-feb25`

## exp-215

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · hmmt-nov25 · Classical expectation · archived-checksummed

native 0/30 · final 0/30 · COMPLETE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/hmmt-nov25`

## exp-216

[qmemory-v3](../../docs/models/attention/qmemory-v3.md) · Hub task · ifeval · Classical expectation · archived-checksummed

UNAVAILABLE · UNAVAILABLE

Source — [vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/evaluation-summary.json](https://huggingface.co/vtava/QCeNN-24-QMemory-Qwen3.5-0.8B-V3/blob/54ea09043fb196c090edfa7ed066926ff6b6e46e/evaluation-summary.json) · `tasks/ifeval`

## exp-217

[qcenn32-v6.3.2-release](../../docs/models/qcenn32/qcenn32-v6.3.2-release.md) · Teacher-forced sample · Measured restricted buckets · archived-checksummed

examples 64, shots_per_example 2048, total_shots 1.3107e+05 · QUALITY_PASS

Source — [vtava/QCeNN-LM-v6.3.2/evaluation.json](https://huggingface.co/vtava/QCeNN-LM-v6.3.2/blob/702e46b0cf5405edff4a310dcab855660a826b4f/evaluation.json) · `measured`

## exp-218

[qcenn-laya-v0.8.0](../../docs/models/laya/qcenn-laya-v0.8.0.md) · Training split, 60 held-out cases per workflow · Exact predictions · diagnostic

Lexical ridge 819/1,200 · structured linear 907/1,200 · parity 899/1,200 · without parity 902/1,200 · Development pilot

Source — [results/summaries/laya-v0.8-pilot.csv](../../results/summaries/laya-v0.8-pilot.csv)

## exp-219

[laya-typed-v0.9.0](../../docs/models/laya/laya-typed-v0.9.0.md) · 6q soft, official split, 4,096 shots per decision · Aer counts · archived-checksummed

70.75% (1,415/2,000) · Exploratory

Source — [laya-v090/reference/metrics.csv](../../laya-v090/reference/metrics.csv) · `6q soft`

## exp-220

[laya-typed-v0.9.0](../../docs/models/laya/laya-typed-v0.9.0.md) · 7q soft, official split, 4,096 shots per decision · Aer counts · archived-checksummed

72.85% (1,457/2,000) · Exploratory

Source — [laya-v090/reference/metrics.csv](../../laya-v090/reference/metrics.csv) · `7q soft`

## exp-221

[laya-typed-v0.9.0](../../docs/models/laya/laya-typed-v0.9.0.md) · 8q soft, official split, 4,096 shots per decision · Aer counts · archived-checksummed

72.75% (1,455/2,000) · Exploratory

Source — [laya-v090/reference/metrics.csv](../../laya-v090/reference/metrics.csv) · `8q soft`

## exp-222

[laya-text](../../docs/models/laya/laya-text.md) · AG News 7q, original panel, 4,096 shots per input · Aer counts · archived-checksummed

82.25% (329/400) · Exploratory

Source — [laya-bench/reference/text/ag-summary.json](../../laya-bench/reference/text/ag-summary.json) · `original`

## exp-223

[laya-text](../../docs/models/laya/laya-text.md) · AG News 7q, fresh panel, 4,096 shots per input · Aer counts · archived-checksummed

85.75% (343/400) · Exploratory

Source — [laya-bench/reference/text/ag-summary.json](../../laya-bench/reference/text/ag-summary.json) · `fresh`

## exp-224

[laya-text](../../docs/models/laya/laya-text.md) · AG News 8q, original panel, 4,096 shots per input · Aer counts · historical

82.25% (329/400) · Exploratory

Source — [laya-bench/TEXT8.md](../../laya-bench/TEXT8.md) · `AG News / original`

## exp-225

[laya-text](../../docs/models/laya/laya-text.md) · AG News 8q, fresh panel, 4,096 shots per input · Aer counts · historical

84.25% (337/400) · Exploratory

Source — [laya-bench/TEXT8.md](../../laya-bench/TEXT8.md) · `AG News / fresh`

## exp-226

[laya-text](../../docs/models/laya/laya-text.md) · Banking77 7q, original panel, 4,096 shots per input · Aer counts · archived-checksummed

62.75% (251/400) · Exploratory

Source — [laya-bench/reference/text/bank-hash-summary.json](../../laya-bench/reference/text/bank-hash-summary.json) · `original`

## exp-227

[laya-text](../../docs/models/laya/laya-text.md) · Banking77 7q, fresh panel, 4,096 shots per input · Aer counts · archived-checksummed

64.25% (257/400) · Exploratory

Source — [laya-bench/reference/text/bank-hash-summary.json](../../laya-bench/reference/text/bank-hash-summary.json) · `fresh`

## exp-228

[laya-text](../../docs/models/laya/laya-text.md) · Banking77 8q, original panel, 4,096 shots per input · Aer counts · historical

69.25% (277/400) · Exploratory

Source — [laya-bench/TEXT8.md](../../laya-bench/TEXT8.md) · `Banking77 / original`

## exp-229

[laya-text](../../docs/models/laya/laya-text.md) · Banking77 8q, fresh panel, 4,096 shots per input · Aer counts · historical

70.25% (281/400) · Exploratory

Source — [laya-bench/TEXT8.md](../../laya-bench/TEXT8.md) · `Banking77 / fresh`
