# Repository audit

## Baseline and scope

The starting point is [main at 354926d](https://github.com/vtavakkoli/QCeNN-QML/commit/354926dde814e8552347da0353b10c4b94077038). The checkout contained 493 tracked files, 323 Python files, 89 Markdown files, 38 workflows and 342 commits reachable from that tip. The simple README path history has 37 commits. The initial fetch had 71 remote branch tips excluding the symbolic default. No tip was outside main's ancestry. The review also covered the 61 merged PR records and the qcenn-laya-v1.0.0 tag and release. A file inventory, Python import and symbol scan, Markdown headings, commands and numeric statements, Git object paths and workflow dependencies informed the [registry](../../configs/model-registry.json).

Baseline regression in a detached checkout completed with 654 passes, four skips and 14 passing subtests. Three skips require CUDA and one is an opt-in MPS integration. The independent Laya package needs its own installation. The initial collection without it failed import. Installation with package dependencies available resolved that setup problem.

## Findings and disposition

| Finding | Resolution |
|---|---|
| Chronological README mixed early pending claims and current studies | Replace navigation with a family index and cross-link the [original snapshot](https://github.com/vtavakkoli/QCeNN-QML/blob/354926dde814e8552347da0353b10c4b94077038/README.md). Historical documentation stays attributable to its revision |
| V0.5 archive linked as if still at root | Repair relative links. Keep retired channel and QROM studies outside active dispatch |
| Two card templates expected a release root | Resolve license and citation in the source tree and rewrite these links to bundle-local files during export |
| Laya snapshots repeat three research guides and a notice | Preserve the independent distribution and DOI. Use the root guides for current work |
| Laya package reported only terminal summary availability | The subsequently inspected Hub report includes paired references. See [the four records](../results/ledger.md#exp-009) |
| The earlier README listed QCeNN-24 as pending | Keep the prior 1/4/6-layer values historical. The later Hub snapshots are partial expectation studies. They cannot close a measured full-model gate |
| Family names overlap | Separate V6.3 NLL and coherent studies, V6.3.6 recovery, V8.6 sequence and specialist, and both V8.9 paths |
| V8.8 scores disagree between sources | Preserve the source digest, checkpoint and scoring rule. Both claim sets are shown separately |
| Import paths and launcher working directories are stateful | Leave executable modules, shell names and result roots intact. A source change during a frozen study correctly trips provenance checks |

## Evidence search

Only three tracked result summaries and two compact raw archives were located in the original history. Search included report, pipeline-report, summary, selection, status, verification, held-out, analysis and training JSON, CSV tables, REPORT.md, logs, ZIPs, releases, prior README screens, and archived protocol notes. The original ignore rules excluded results, artifacts and weights by default. Ignored paths cannot be recovered from Git without a prior tracked copy.

The GitHub inventory returned 813 artifact entries at review time, mainly repeated proxy and simulator CI runs. Fifteen representative or distinct artifacts were downloaded and checked against recorded digests, including seven V4 archives, two Laya pilots, FastEval, release files and historical and recent simulator examples. Repeated smoke artifacts were sampled. They are not independent replications. The FastEval and pilot prediction-file hashes matched their reports. Historical jobs and available logs were checked selectively. Expired and private logs cannot be guaranteed complete.

The review also considered 45 supplied archives, reports or logs, six public Hub repositories and the Laya Zenodo archive. The archive MD5 matched `4c71be6bdfda4f015bf13214183ee081`. [Source digests](../../evidence/manifests/sources.json) include inventory entries without scored observations. Original archives with prompts, checkpoints and host paths were left outside Git. The repository verifier checked 188 raw readouts, 23 QPY examples and 176 source files in the core archive. This proves consistency within the verifier's scope.

No live LRZ filesystem was mounted. For missing runs use [offline collection](../reproducibility/evidence.md). No V8.9 full campaign or independent physical execution record was recovered. Do not infer completion from an implementation, a workflow or a validation-only checkpoint.

## Dependency and workflow review

`scripts` may import siblings and `examples`, and many launchers change to the checkout root. The [study utilities](../../src/qcenn_qml/study_utils.py) use task signatures and provenance, and [GPU dispatch](../../src/qcenn_qml/gpu_dispatch.py) has explicit resource constraints. Read cached metadata with the original runner. Do not relocate model classes or bypass provenance checks to resume an interrupted job.

The existing [CPU workflow](../../.github/workflows/ci.yml) installs the project, collects all tests and runs bounded studies. Reuse its pytest discovery for catalog, link, evidence and launcher validation. Keep hardware qualification and long scientific campaigns separate. Similar-looking workflows have distinct runner flags, scientific failure statuses, artifacts and release permissions. Their externally referenced names and triggers remain unchanged. The new parametrized launcher checks share one matrix without duplicating workflow setup.

### Workflow inventory

| File | Recorded purpose | Referenced code and test paths |
|---|---|---|
| [ci](../../.github/workflows/ci.yml) | Test quantum inference circuits | See workflow steps |
| [laya-fast50](../../.github/workflows/laya-fast50.yml) | Laya FastEval-50 | experiments/launch_laya_fast50.py, src/qcenn_qml/laya_fast50.py, tests/test_laya_fast50.py |
| [laya-quantum-core](../../.github/workflows/laya-quantum-core.yml) | Laya quantum decision core | experiments/launch_laya_quantum_core.py, src/qcenn_qml/laya_quantum_core.py, tests/test_laya_quantum_core.py |
| [laya-v040](../../.github/workflows/laya-v040.yml) | QCeNN-Laya V0.40 | src/qcenn_qml/laya_v040.py, scripts/run_qcenn_laya_v040.py, experiments/launch_qcenn_laya_v040.py, tests/test_laya_v040.py |
| [laya-v060](../../.github/workflows/laya-v060.yml) | QCeNN-Laya 0.6.0 pilot | src/qcenn_qml/laya_v060.py, src/qcenn_qml/laya_pilot_data.py, src/qcenn_qml/laya_cases.py, src/qcenn_qml/laya_encoding.py, experiments/launch_qcenn_laya_v060.py, tests/test_laya_v060.py |
| [qcenn-laya-release](../../.github/workflows/qcenn-laya-release.yml) | Publish QCeNN-Laya 1.0.0 | See workflow steps |
| [qcenn-v660](../../.github/workflows/qcenn-v660.yml) | QCeNN V6.6 and V6.8 circuit checks | scripts/run_qcenn_v660.py, scripts/refine_qcenn_v660.py, scripts/run_qcenn_v650.py, src/qcenn_qml/quantum_decoder_v650.py, src/qcenn_qml/quantum_decoder_v680.py, tests/test_qcenn_v680.py, tests/test_qcenn_v660.py |
| [qcenn32-v5](../../.github/workflows/qcenn32-v5.yml) | QCeNN-32 V5 amplitude circuits | src/qcenn_qml/qcenn32.py, scripts/run_qcenn32_v5.py, tests/test_qcenn32.py |
| [qcenn32-v51](../../.github/workflows/qcenn32-v51.yml) | QCeNN-32 V5.1 query-dual readout | src/qcenn_qml/qcenn32_v51.py, scripts/run_qcenn32_v51.py, tests/test_qcenn32_v51.py |
| [qcenn32-v52](../../.github/workflows/qcenn32-v52.yml) | QCeNN-32 V5.2 shot-aware distillation | src/qcenn_qml/qcenn32_v52.py, scripts/train_qcenn32_v52.py, scripts/run_qcenn32_v51.py, tests/test_qcenn32_v52.py |
| [qcenn32-v53](../../.github/workflows/qcenn32-v53.yml) | QCeNN-32 V5.3 measured decoder | src/qcenn_qml/qcenn32_v53.py, scripts/*qcenn32_v53.py, tests/test_qcenn32_v53.py |
| [qcenn32-v54](../../.github/workflows/qcenn32-v54.yml) | QCeNN-32 V5.4 measured decoder | src/qcenn_qml/qcenn32_v54.py, scripts/*qcenn32_v54.py, tests/test_qcenn32_v54.py |
| [qcenn32-v55](../../.github/workflows/qcenn32-v55.yml) | QCeNN-32 V5.5 measured decoder | src/qcenn_qml/qcenn32_v55.py, src/qcenn_qml/qcenn32_v54.py, experiments/launch_qcenn32_precision_rescue.py, scripts/*qcenn32_v55*.py, tests/test_qcenn32_v55.py |
| [qcenn32-v56](../../.github/workflows/qcenn32-v56.yml) | QCeNN-32 V5.6 targeted precision | src/qcenn_qml/**, scripts/run_qcenn32_v5*.py, experiments/launch_qcenn32_v56.py, tests/test_qcenn32_v5*.py |
| [qcenn32-v57](../../.github/workflows/qcenn32-v57.yml) | QCeNN-32 V5.7 variance fusion | src/qcenn_qml/**, scripts/run_qcenn32_v5*.py, experiments/launch_qcenn32_v57.py, tests/test_qcenn32_v5*.py |
| [qcenn32-v58](../../.github/workflows/qcenn32-v58.yml) | QCeNN-32 V5.8 variance allocation | src/qcenn_qml/**, scripts/run_qcenn32_v5*.py, experiments/launch_qcenn32_v58.py, tests/test_qcenn32_v5*.py |
| [qcenn32-v59](../../.github/workflows/qcenn32-v59.yml) | QCeNN-32 V5.9 full model evaluation | src/qcenn_qml/**, scripts/run_qcenn32_v59.py, experiments/*qcenn32_v59*.py, experiments/launch_qcenn32_v60.py, tests/test_qcenn32_v59*.py, tests/test_qcenn32_v60_launcher.py |
| [qcenn32-v60-release](../../.github/workflows/qcenn32-v60-release.yml) | QCeNN V6 final release qualification | experiments/*qcenn32_v60*.py, tests/test_qcenn32_v60_release.py, src/qcenn_qml/** |
| [qcenn32-v60](../../.github/workflows/qcenn32-v60.yml) | QCeNN-32 V6.0 reversible integer hybrid | src/qcenn_qml/**, scripts/run_qcenn32_v60*.py, experiments/launch_qcenn32_v60.py, tests/test_qcenn32_v60.py |
| [qcenn32-v61](../../.github/workflows/qcenn32-v61.yml) | QCeNN V6.1 independent block qualification | src/qcenn_qml/qcenn32_v61.py, scripts/*qcenn32_v61.py, tests/test_qcenn32_v61.py |
| [qcenn32-v62](../../.github/workflows/qcenn32-v62.yml) | QCeNN V6.2 scheduled joint distillation | scripts/run_qcenn32_v62.py, experiments/run_qcenn32_v62.py, tests/test_qcenn32_v62.py |
| [qcenn32-v621](../../.github/workflows/qcenn32-v621.yml) | QCeNN V6.2.1 guarded LR sweep | scripts/run_qcenn32_v621.py, experiments/run_qcenn32_v621.py, tests/test_qcenn32_v621.py |
| [qcenn32-v622](../../.github/workflows/qcenn32-v622.yml) | QCeNN V6.2.2 warm-start refinement | scripts/run_qcenn32_v622.py, experiments/run_qcenn32_v622.py, tests/test_qcenn32_v622.py |
| [qcenn32-v63-coherent](../../.github/workflows/qcenn32-v63-coherent.yml) | QCeNN V6.3 coherent terminal-only | scripts/run_qcenn32_v63_coherent.py, experiments/run_qcenn32_v63.py, tests/test_qcenn32_v63_coherent.py |
| [qcenn32-v63-warmstart](../../.github/workflows/qcenn32-v63-warmstart.yml) | QCeNN V6.3 task NLL | scripts/run_qcenn32_v63.py, experiments/run_qcenn32_v63.py, tests/test_qcenn32_v63.py, tests/test_qcenn32_v63_warmstart.py |
| [qcenn32-v63](../../.github/workflows/qcenn32-v63.yml) | QCeNN V6.3 task NLL | scripts/run_qcenn32_v63.py, experiments/run_qcenn32_v63.py, tests/test_qcenn32_v63.py |
| [qcenn32-v631](../../.github/workflows/qcenn32-v631.yml) | QCeNN V6.3.1 reversible pebbling | src/qcenn_qml/qcoherent_pebble.py, scripts/run_qcenn32_v631.py, experiments/run_qcenn32_v631.py, tests/test_qcenn32_v631.py |
| [qcenn32-v632-release](../../.github/workflows/qcenn32-v632-release.yml) | QCeNN V6.3.2 frozen release | scripts/release_qcenn32_v632.py, scripts/infer_qcenn32_v632_release.py, tests/test_qcenn32_v632_release.py |
| [qcenn32-v632](../../.github/workflows/qcenn32-v632.yml) | QCeNN V6.3.2 coherent student | src/qcenn_qml/qcoherent_student.py, scripts/run_qcenn32_v632.py, experiments/run_qcenn32_v632.py, experiments/launch_qcenn32_v632.sh, tests/test_qcenn32_v632.py |
| [qcenn32-v633](../../.github/workflows/qcenn32-v633.yml) | QCeNN V6.3.3 byte-level parallel study | src/qcenn_qml/qcoherent_byte.py, scripts/run_qcenn32_v633.py, experiments/launch_qcenn32_v633.py, tests/test_qcenn32_v633.py |
| [qcenn32-v634](../../.github/workflows/qcenn32-v634.yml) | QCeNN V6.3.4 adaptive byte study | src/qcenn_qml/qcoherent_adaptive.py, scripts/run_qcenn32_v634.py, scripts/fast_eval_qcenn32_bytes.py, experiments/launch_qcenn32_v634.py, tests/test_qcenn32_v634.py |
| [qcenn32-v635](../../.github/workflows/qcenn32-v635.yml) | QCeNN V6.3.5 streaming study | src/qcenn_qml/qcoherent_stream.py, scripts/run_qcenn32_v635.py, scripts/fast_eval_qcenn32_v635.py, experiments/launch_qcenn32_v635.py, tests/test_qcenn32_v635.py |
| [qcoherent-v41](../../.github/workflows/qcoherent-v41.yml) | QCoherent V4.1 scale and workspace tests | src/qcenn_qml/qcoherent_*.py, src/qcenn_qml/qwen35_qcoherent*.py, scripts/run_qcoherent_v41.py, tests/test_qcoherent_v41.py |
| [qcoherent-v42](../../.github/workflows/qcoherent-v42.yml) | QCoherent V4.2 full-width target and integer circuits | src/qcenn_qml/qcoherent_full.py, src/qcenn_qml/reversible_integer.py, scripts/run_qcoherent_v42.py, tests/test_qcoherent_v42.py |
| [qwen-final](../../.github/workflows/qwen-final.yml) | QCeNN final model surrogate tests | src/qcenn_qml/qwen35_final.py, scripts/*qwen35_final.py, tests/test_qwen35_final.py |
| [qwen-qcoherent](../../.github/workflows/qwen-qcoherent.yml) | QCoherent V4 reversible decoder | src/qcenn_qml/qwen35_qcoherent*.py, scripts/run_qwen35_qcoherent.py, tests/test_qwen35_qcoherent.py |
| [qwen-qfull](../../.github/workflows/qwen-qfull.yml) | QFull arithmetic and actual Qwen class tests | src/qcenn_qml/qwen35*.py, scripts/*qwen35_qfull.py, tests/test_qwen35_qfull.py |
| [qwen-qmemory](../../.github/workflows/qwen-qmemory.yml) | QMemory persistent quantum state tests | src/qcenn_qml/qwen35*.py, scripts/*qwen35_q*.py, tests/test_qwen35_qmemory.py |
