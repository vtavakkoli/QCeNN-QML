# QCeNN-QML consolidation report

This report describes the original consolidation snapshot. For the current tree see the [catalog](../README.md), [results ledger](../results/ledger.md) and [path changes](migration-guide.md).

## Integration record

- Original main commit — [354926dde814e8552347da0353b10c4b94077038](https://github.com/vtavakkoli/QCeNN-QML/commit/354926dde814e8552347da0353b10c4b94077038).
- Dedicated integration branch — `consolidation/research-platform`.
- Final implementation commit SHA — [98f53ee5e822d0b5522e83aab5f49b9c3e163ab1](https://github.com/vtavakkoli/QCeNN-QML/commit/98f53ee5e822d0b5522e83aab5f49b9c3e163ab1). Implementation tree `581f8e25d5680c9b718f9062ac5c10bc822a4681`.
- The report is committed separately. Its first commit is the integration tip for this revision. Resolve it with `git log --diff-filter=A -1 --format=%H -- docs/development/consolidation-report.md`. A Git commit cannot embed its own computed SHA.

Git trees are compared by object ID across the local and remote commits. Integration uses a non-forced fast-forward against the original main SHA. No tag changes, research branch deletion, archived release changes, model publication or training are part of this migration.

## Directory trees

Counts are tracked files, grouped by the first directory. Expand either tree using `git ls-tree -r --name-only REVISION`. The after column includes this report.

| Path | Before | After | Role |
|---|---:|---:|---|
| Root files | 9 | 13 | Main narrative, project and research metadata, contribution and security policies, changelog, roadmap, preserved V6.3.6 recovery |
| .github/workflows | 38 | 38 | CPU tests, operator qualification, campaigns, release automation |
| configs | 0 | 2 | Registry and field reference |
| docs | 76 | 179 | Protocols, guides, family pages, evidence ledger and three SVG figures |
| evidence | 7 | 8 | Historical raw records and source digests |
| examples | 6 | 6 | Fixtures and example inputs |
| experiments | 38 | 38 | Scientific campaigns |
| packages | 22 | 22 | Independent Laya distribution |
| results | 2 | 4 | Historical report and curated numerical observations |
| scripts | 96 | 96 | Native runners, local exports and explicit publication |
| src | 107 | 109 | Existing module graph plus CLI and evidence collection |
| tests | 92 | 93 | Existing scientific coverage plus platform contracts |
| tools | 0 | 3 | Evidence, rendering and validation |
| **Total** | **493** | **611** | **118 additions. No removals or renames** |

## Inventory and migration

The [complete index](../README.md) contains 85 model, variant and protocol IDs. This includes eight memory and historical entries, 22 attention and transformer entries, 30 QCeNN-32 entries, six Laya entries, seven language entries and twelve generative entries. These are not 85 pretrained checkpoints. The [comparison matrix](../models/comparison.md) and [machine-readable inventory](../../configs/model-registry.json) map each to implementations, dependencies, execution paths and evidence. The model pages use a common 25-section format with links to the original protocols.

The [audit](repository-audit.md) records the historical and workflow review. New documentation covers [setup](../getting-started/setup.md), [architecture](../architecture/atlas.md), [protocols](../benchmarks/protocols.md), [controls](../benchmarks/references.md), [LRZ](../infrastructure/lrz.md), [distribution](../deployment/distribution.md), [evidence](../reproducibility/evidence.md), [naming](naming-conventions.md), [versions](versioning-policy.md) and [migration](migration-guide.md). The root guide links these resources. No runtime source, public module or previously published guide moved. Original mixed-case paths remain stable. The retired diffusion code retains tests but has no active catalog action. The V8.9 quantum-first route remains independent of the hybrid decoder. Exporters preserve bundle-local license and citation links after template repairs.

## Evidence and gaps

The [ledger](../results/ledger.md) contains 217 observations linked to [full metrics](../../results/summaries/experiments.json) and an [80-entry source inventory](../../evidence/manifests/sources.json). These include individual task rows, failed or unavailable panels, interim snapshots and repeated studies. There are four scoped verified-raw entries, 121 archived and checksummed entries, 41 failures, 19 diagnostics, 15 historical entries, nine pending entries, six user-reported entries and two estimates.

| Scope | Finding | Constraint |
|---|---|---|
| [MNIST](../results/ledger.md#exp-002) | 12.5% retained, 7.5% reset, 87.5% centroid | Two seeds. Smoke only |
| [QSV-X](../results/ledger.md#exp-004) | 3.22583 NLL on 8,128 predictions | Partial, no measured circuits |
| [V5.6](../results/precision.svg) | Seven full precision configurations missed their gates | One prediction per final configuration |
| [V6.3.2](../results/ledger.md#exp-217) | 64 sampled examples, 131,072 shots | Restricted buckets including OTHER |
| [Laya](../results/ledger.md#exp-015) | 70/300 vs 66/300 classical and 84/300 teacher | Two separate typed pilots failed |
| [V8.5](../results/ledger.md#exp-069) | No-copy arm failed while copy-enabled trials passed | Paraphrase transfer varied by checkpoint |
| [V8.6](../results/ledger.md#exp-076) | 91/93 controlled answers at 256 shots | Restricted position-specific support |
| [V8.7](../QCeNN_V870.md) | 75/93 controlled, 0/64 open QA | Selected dephased control tied |
| [V8.8](../results/paired.svg) | Hub letter scores tied at 130/350. Archived letter scores were 128 vs 129 | Checkpoint hashes differ. Both continuation comparisons tied at 100/350 |

Forty-six registry entries point to at least one ledger record, including historical references and shared releases. The remaining 39 have no reconciled ledger row. Their original protocols remain accessible. To enumerate these gaps use the following command.

```bash
jq -r '.models[] | select(.evidence | length == 0) | .id' configs/model-registry.json
```

No direct LRZ filesystem access, complete V8.9 benchmark, independent replay of large Hub checkpoints or physical-QPU run was available. Agent-side evidence discovery cannot recover untracked cluster-only material. Use the [collector](../../tools/collect_experimental_evidence.py) on the original host. Retain private artifacts there. Hash verification establishes integrity for the inspected bytes only.

## Validation and outstanding work

Local validation used Python 3.12.16, NumPy 2.5.5, Qiskit 2.6.1, Aer 0.18.2, CPU PyTorch 2.10.0 and Transformers 5.25.1.

| Check | Result |
|---|---|
| Original detached checkout | 654 passed, 4 skipped, 14 subtests passed, 91 warnings |
| First working-tree attempt | 653 passed, 1 failed, 4 skipped. Source files changed during the sharded MNIST test. Two workers rejected the changed provenance. Isolated reruns passed |
| Fixed checkout after source additions | 654 passed, 4 skipped, 14 subtests passed, 91 warnings. GPU profile, two CUDA checks and opt-in native MPS test skipped |
| Exporter regression after card changes | 12 passed and 4 subtests passed, including V8.8 publication guards |
| New platform tests on the integrated files | 15 passed, including registry validation, internal Markdown links, SVG parsing, renderer consistency, licensing checks, launchers and privacy fixtures |
| Installation | Built and installed the root package locally, compared installed registry bytes and enumerated 85 IDs outside the checkout. Separate Laya package tests had two passes and four passing subtests after installing the package |
| Local smoke | Digits proxy and fixture-based corpus generation ran. Both V8.6 specialist and V8.7 verified archive setup and generated “The cat is sleeping near the river.” using Aer, 256 shots and one thread |
| Operator checks | V8.6 marginal error 1.82 × 10⁻⁷. V8.7 passed 21 checks with maximum TV 9.67 × 10⁻¹¹. Both archived V8.8 scoring audits passed |
| Static and data checks | 18 Bash launchers parsed, Python compilation completed with pre-existing escape warnings, ZIP integrity checked, Git whitespace and generated artifacts checked |

The full original suite and the later export and platform checks ran separately. Remote CI is a separate signal. No scientific threshold was lowered. Keep a fixed source tree for each experiment. Next, recover remaining LRZ manifests, preregister a fresh V8.9 instruction panel, compare linked readout with independent and matched classical controls, and measure costs including host processing. See [roadmap](../../ROADMAP.md).
