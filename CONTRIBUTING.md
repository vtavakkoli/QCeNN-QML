# Contributing to QCeNN-QML

Read [AGENTS.md](AGENTS.md) and the [research license](LICENSE). Use [stable identifiers](docs/development/naming-conventions.md). Include operator-level parity, an explicit classical boundary, a control, a resource budget and a failure case for each new architecture. Never select on held-out data or silently route failed measurements to a classical prediction.

Update [the registry](configs/model-registry.json) and link reviewed [evidence](docs/reproducibility/evidence.md). Avoid editing generated model pages directly. Stage new Markdown before link checks and run from a stable checkout.

```bash
python tools/render_catalog.py
python tools/validate_research.py
python -m pytest -q
git diff --check
```

Keep GPU qualification, expensive simulation and scientific campaigns explicit. Include seed, checkpoint hash, dataset revision, sampling protocol and hardware with any result. Identify skipped tests and unavailable dependencies. Review [security guidance](SECURITY.md) before sharing artifacts.
