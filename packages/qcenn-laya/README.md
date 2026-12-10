# QCeNN-Laya: Towards Quantum-Native Decision Intelligence

**Version 1.0.0 — initial research source package**

[![DOI](https://zenodo.org/badge/github/1432677763.svg)](https://doi.org/10.5281/zenodo.25073043)
[![QCeNN-Laya v1.0.0 DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25073044-blue)](https://doi.org/10.5281/zenodo.25073044)

Archive DOI: [10.5281/zenodo.25073044](https://doi.org/10.5281/zenodo.25073044). [Release assets](https://github.com/vtavakkoli/QCeNN-QML/releases/tag/qcenn-laya-v1.0.0).

QCeNN-Laya investigates measurement-based decision circuits using 24–32 logical qubits. The fixed-gate quantum core supports binary, typed and multiclass decisions (up to 77 labels). The separate FastEval architecture uses classical input-dependent rotation compilation. The original Laya neural network is not needed for frozen quantum-core inference. Classical encoding, optimization, circuit compilation and decoding remain part of the system.

## Installation

From a clone of [QCeNN-QML](https://github.com/vtavakkoli/QCeNN-QML):

```bash
python -m pip install ./packages/qcenn-laya
qcenn-laya --version
```

To build a source archive and wheel:

```bash
cd packages/qcenn-laya
python -m pip install build
python -m build
```

Run package tests with `python -m pip install -e '.[test]'` and `python -m pytest -q` from the package directory.

## Frozen inference

Requires an exported four-task quantum-core checkpoint bundle from the upstream LRZ run. The package does not contain model weights, teacher weights, datasets or private logs.

```bash
printf '%s\n' '{"state":"The team won the championship."}' > request.json
qcenn-laya --root /path/to/verified-bundle --task ag-news --request request.json --shots 1024
```

For typed decisions, include `workflow`, `name`, `question` and `state` matching a trained schema. The CLI verifies the task report and SHA-256 checkpoint digest, requires a completed diagnostic, and returns terminal simulator counts. A tie produces no answer. Only load checkpoint files from a trusted source.

To train and export the original run on LRZ, use the [upstream launcher and exporter](https://github.com/vtavakkoli/QCeNN-QML/blob/f5f643c5015461fd8b31a4a14d289adb1374bdbb/docs/LAYA_QUANTUM_CORE.md) from the repository root. See also the [FastEval reference](https://github.com/vtavakkoli/QCeNN-QML/blob/f5f643c5015461fd8b31a4a14d289adb1374bdbb/docs/LAYA_FAST50_LRZ.md). The installed package exposes the circuit and fitting primitives, but the upstream experiment launchers are not included in the wheel.

## Evidence and scope

The documented CPU FastEval reference (a distinct checkpoint family) reports 70/300 quantum student answers correct, 66/300 matched classical, and 84/300 Laya teacher. These diagnostic results do not establish benchmark-wide parity or quantum advantage. The earlier typed-decision pilot failed its quality thresholds. Physical QPU execution is not established. The version number identifies the software release, not a passed scientific accuracy gate.

The upstream snapshot is [f5f643c50154](https://github.com/vtavakkoli/QCeNN-QML/commit/f5f643c5015461fd8b31a4a14d289adb1374bdbb). The circuit implementations are copied unchanged under a separate import namespace.

## License and citation

QCeNN-QML — Vahid Tavakkoli (2026), https://github.com/vtavakkoli/QCeNN-QML. Research/software authors: Vahid Tavakkoli and Kabeh Mohsenzadegan. This is source-available software under the existing custom non-commercial research / paid-commercial license, not an OSI-approved open-source license. Commercial use requires a separate paid written license. Third-party dependencies and models retain their own licenses. Preserve LICENSE, NOTICE.md and CITATION.cff and cite the underlying QCeNN-QML research as required by LICENSE.

## Versioned distribution

The [release workflow](https://github.com/vtavakkoli/QCeNN-QML/actions/workflows/qcenn-laya-release.yml) builds and tests the wheel before publishing Python distribution files and checksums to [GitHub Releases](https://github.com/vtavakkoli/QCeNN-QML/releases). It also publishes the CPU simulator container to GitHub Container Registry as `ghcr.io/vtavakkoli/qcenn-laya:1.0.0`. Container access follows GitHub Packages visibility settings; private packages require authentication. The container does not include trained checkpoint files or physical QPU access.

```bash
docker run --rm ghcr.io/vtavakkoli/qcenn-laya:1.0.0 --version
```


See [experimental evidence and layerwise design](docs/EXPERIMENTAL_EVIDENCE.md) for all currently documented Laya measurements.
