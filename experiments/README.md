# Experiment launchers

Launchers coordinate training, validation and evaluation across processes. Run from the checkout root with a fresh output directory and explicit resource limits. Some defaults assume a large compute allocation.

| Study | Launcher | Protocol |
|---|---|---|
| Laya visibility | [launch_laya_visibility.py](launch_laya_visibility.py) | [Synthetic checks and teacher study](../docs/benchmarks/laya-visibility.md) |
| Structured decisions | [launch_laya_v080.py](launch_laya_v080.py) | [V0.8 pilot and full study](../docs/benchmarks/laya-v0.8.md) |
| Laya multiple choice | [launch_laya_fast50.py](launch_laya_fast50.py) | [FastEval](../docs/LAYA_FAST50_LRZ.md) |
| QCeNN-32 streaming | [launch_qcenn32_v635.py](launch_qcenn32_v635.py) | [V6.3.5](../docs/QCENN32_V635.md) |
| Decoder conversion | [launch_qcenn_v650.py](launch_qcenn_v650.py) | [V6.5](../docs/QCeNN_V650.md) |
| Hybrid generation | [launch_qcenn_v890.py](launch_qcenn_v890.py) | [V8.9 hybrid](../docs/QCeNN_V890.md) |
| Quantum-first generation | [launch_qcenn_v890_quantum.py](launch_qcenn_v890_quantum.py) | [V8.9 quantum-first](../docs/QCeNN_V890_QUANTUM_FIRST.md) |

See the [full catalog](../docs/README.md) for earlier releases. For a single prediction use the [local Router](../docs/getting-started/laya.md).
