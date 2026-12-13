# Versioning policy

| Axis | Identifier and change rule |
|---|---|
| Software | Project metadata, package __version__ and CITATION.cff agree on 0.6.1. Change together at a software release |
| Architecture | Registry ID, family and version. Branching successors are allowed. A shared version does not imply shared weights |
| Checkpoint | Hash of the original serialized candidate, with training configuration, tokenizer and seed. Never silently replace a frozen candidate |
| Benchmark | Pin runner commit, scoring rule, option and sample order, context, thresholds and budgets. Any change creates a new comparison cohort |
| Dataset | Store dataset repository/revision or file digest, split IDs and exclusions independently of checkpoint version |
| Publication | Preserve immutable tags, cited releases and DOI metadata. Laya 1.0.0 has version DOI [10.5281/zenodo.25073044](https://doi.org/10.5281/zenodo.25073044) and concept DOI [10.5281/zenodo.25073043](https://doi.org/10.5281/zenodo.25073043) |

Implementation and validation are separate. Implemented denotes code presence. Deprecated disables routing. Archived refers to a release snapshot. Incomplete validation means evidence is insufficient to classify a scientific result. Smoke-tested concerns execution. Simulator validation applies only to the scoped operator, with measured-simulator validation requiring sampled execution. Experimental evaluation records a scored study. Quality gate status applies only to the named protocol. Physical-QPU-validated requires hardware and job provenance. No current entry carries that designation.
