# Naming conventions

| Element | Rule | Example |
|---|---|---|
| Module, function | snake_case | `quantum_diffusion_v890.py`, `evaluate_model` |
| Class | PascalCase | `QuantumFirst89` |
| Test | test_ prefix | `test_research_platform.py` |
| Model, guide, config | Lowercase kebab-case with dotted architecture version | `qcenn-v8.9-quantum-first`, `qcenn-v8.9-quantum-first.md` |
| Experiment | Model, protocol, seed and unique run suffix | `qcenn-v8.9-quantum-first-fast50-s890-r01` |
| Tag | Explicit release family and semantic version | `qcenn-laya-v1.0.0` |

Use a separate ID when output support, runtime backbone or verification scope changes. Keep unversioned IDs for genuinely unnumbered studies. Repository entry files such as README.md keep their conventional names. Existing mixed-case guides, Python imports, shell names and artifact names are compatibility interfaces. Never rename a checkpoint file solely for style. See [migration policy](migration-guide.md).
