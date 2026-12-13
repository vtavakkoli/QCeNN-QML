# Reproducible evidence

[Ledger](../results/ledger.md) · [Experiment data](../../results/summaries/experiments.json) · [Source hashes](../../evidence/manifests/sources.json)

## Collect on LRZ

Run from the checkout with Python 3.10+ and a new destination outside the run tree. The tool requires no model dependencies, network, GPU or training.

```bash
python tools/collect_experimental_evidence.py --run-root results/ --output qcenn-evidence.zip
unzip -t qcenn-evidence.zip
unzip -p qcenn-evidence.zip manifest.json | python -m json.tool | less
```

The installed equivalent is `qcenn collect-evidence --run-root results/ --output qcenn-evidence.zip`. Supply `--model qcenn-v8.7` only for a homogeneous subtree. Never assign one model to a mixed results root.

The ZIP contains manifest.json and SHA256SUMS. Source IDs hash POSIX paths relative to the run root. Each summary retains a separate digest of the original bytes. To match a file locally use `printf %s 'trial/report.json' | sha256sum` and `sha256sum trial/report.json` from that root. Keep the path mapping private. Hashes can be guessed for common names.

Only allowlisted scalar metrics and known labels are extracted. CSV summaries cover at most the first 100 rows. Markdown, logs and archives get inventory entries only. Files over 8 MiB get size and state only. Changing, malformed or unreadable files remain visible. Dot directories and symlinks are skipped. The collector does not deserialize weights, traverse nested archives or reconstruct arbitrary experiment schemas. Review summaries before sharing. Opaque hashes and numeric identifiers can still be sensitive. Keep full readouts, signed receipts and original inputs on their source machine.

## Promote a reviewed record

Add immutable source bytes, SHA-256 and a public link where permitted to the manifest. Use `record` in [evidence.py](../../src/qcenn_qml/evidence.py) for a schema-v1 row. Give the row an unused ID, protocol and execution mode, and link its ID in the registry. Null means missing or inapplicable. Zero is observed. Preserve nested metric names, denominators, split provenance, hashes, device details and acceptance semantics. `member` can be an archive member or a report dictionary key. Resource fields refer to the recorded scope. Per-call and campaign shot counts must be identified by the protocol. Retain the report's status independently of quality and verification. Repeated plans, intermediate snapshots and retries must never be pooled as independent repeats.

| Classification | Minimum interpretation |
|---|---|
| verified-raw | Raw readouts and checksums checked against the repository evidence verifier within its scope |
| archived-checksummed | Source report or archive hashed. Numerical replay requires the original bundle |
| historical | Documentation or an earlier README. Raw observations unavailable here |
| user-reported | Supplied terminal result. Link the original report separately if recovered |
| diagnostic | Preliminary, incomplete or narrowly scoped experiment |
| theoretical | Planned resources or analytical bound |
| pending | Planned or unfinished execution |
| failed | Missed quality threshold, resource block or execution failure. Inspect status |

The [v0.3 verifier](../../scripts/verify_quantum_evidence.py) checks raw artifacts. From a trusted extracted source, run `python scripts/verify_quantum_evidence.py PATH_TO_EXTRACTED_ROOT`. Compact exports cannot replace full replay archives. For V8.8 use the [arithmetic audit](../benchmarks/protocols.md). Regenerate with `python tools/render_catalog.py` and run `python tools/validate_research.py` after staging new Markdown. Before accepting a comparison, check matched item IDs, controls, leakage and resource budgets manually.
