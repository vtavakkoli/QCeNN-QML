# Model registry v1

Edit [model-registry.json](model-registry.json) and run `python tools/render_catalog.py` from the repository root. The [validator](../tools/validate_research.py) checks the schema, source hashes and links. The installed package reads the same registry through the share directory.

- `id` is a stable key. `family` references the top-level family map. `architecture_version` may be null for named, unnumbered mechanisms.
- `predecessors` and `successors` are reciprocal conceptual links. A variant, recovery utility or release may inherit a protocol without new fitting.
- `implementation`, `tests`, `documentation` and `protocol` use repository-relative paths. New code retains original import paths and entry points.
- `commands` stores argument arrays. Omitted actions are unavailable through the wrapper. A runner may require paths and options. A benchmark in `benchmarks` describes the scientific scope and may require a separate native launcher.
- `backbone` describes runtime weights. `teacher` describes training or reference dependencies. Read `classical_dependencies` and `generation` together. A null backbone does not imply hardware execution.
- `logical_qubits` is a human-readable width expression where dimensions vary. An experiment records its actual width as a number when known. `backends` lists supported methods, independent of validation.
- `evidence` uses a filename followed by the record key after a hash. Find the object by its `id` or visit the [linked ledger](../docs/results/ledger.md). Release and research versions may point to the same result.
- `implementation_status` and `validation_status` follow [versioning rules](../docs/development/versioning-policy.md). An empty evidence list means a reconciliation gap. Check the original research protocol before drawing conclusions.
