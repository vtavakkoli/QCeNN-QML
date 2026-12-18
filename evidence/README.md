# Evidence and provenance

The [ledger](../docs/results/ledger.md) links individual observations to their [source manifest](manifests/sources.json). A file hash identifies a source exactly. Its presence does not establish independent replication.

- [Quantum core](quantum-core-v03/README.md) and [recurrent MNIST](recurrent-mnist-smoke/README.md) contain retained small-run evidence.
- [Typed Decisions](../laya-v090/verified) includes per-decision counts and [paired comparisons](../laya-v090/verified/paired.csv).
- The text study provides [seven-qubit summaries](../laya-bench/reference/text) and an [eight-qubit report](../laya-bench/TEXT8.md). The ledger identifies which source supports each row.
- The [structured pilot](../results/summaries/laya-v0.8-pilot.csv) uses the training partition only.

Review the [evidence policy](../docs/reproducibility/evidence.md) before adding observations or distributing archives.
