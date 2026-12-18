# Results policy

[Read the ledger](../docs/results/ledger.md) or inspect the [machine-readable observations](summaries/experiments.json). [Source hashes](../evidence/manifests/sources.json) identify originals. A private archive digest permits matching a copy without granting access to the data.

## Laya results

| Study | Evidence | Evaluation scope |
|---|---|---|
| [Structured pilot](../docs/benchmarks/laya-v0.8.md) | [Per-workflow CSV](summaries/laya-v0.8-pilot.csv) | Exact predictions on a training-split holdout |
| [Typed Decisions](../laya-v090/README.md) | [Metrics](../laya-v090/reference/metrics.csv) · [Raw records](../laya-v090/verified) | 2,000 decisions from 400 cases |
| [Text classification](../laya-bench/README.md) | [7q summaries](../laya-bench/reference/text) · [8q report](../laya-bench/TEXT8.md) | Two disjoint panels of 400 examples per task |

The [ledger](../docs/results/ledger.md#exp-218) separates these observations by evidence source. The eight-qubit text entries transcribe the published report. The repository does not include their raw per-example predictions.

## Adding runs

Only reviewed summaries and lightweight comparisons belong in version control. Existing historical benchmarks stay at their original paths. New run directories remain ignored. Never place weights, raw logs, secrets or datasets in a curated folder. Follow the [collection and validation instructions](../docs/reproducibility/evidence.md).
