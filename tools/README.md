# Catalog maintenance

Run commands from the repository root. Edit the [registry](../configs/README.md), [reviewed observations](../results/summaries/experiments.json) and [source metadata](../evidence/manifests/sources.json) before regenerating derived pages.

```bash
python tools/render_catalog.py
git add docs
python tools/validate_research.py
git diff --cached --stat
```

Stage any new Markdown files you want checked. The validator reads the Git index for filenames and the working tree for content. It checks local links, model relationships, source digests and generated files. Use `python tools/render_catalog.py --check` for a read-only freshness check.

[Collect experimental evidence](collect_experimental_evidence.py) inventories a run directory. Review the [export policy](../docs/reproducibility/evidence.md) before sharing any output.
