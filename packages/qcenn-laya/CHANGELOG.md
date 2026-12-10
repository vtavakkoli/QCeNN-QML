# QCeNN-Laya changelog

## 1.0.0 — initial source package

- Independent `qcenn-laya` Python distribution with a separate import namespace.
- Frozen quantum-core and FastEval/v0.6.0 circuit primitives from QCeNN-QML.
- Checksum-validated frozen quantum-core inference via actual Aer MPS shots.
- Original research license and attribution preserved.
- Trained LRZ checkpoint bundles are distributed separately. Physical QPU execution, broad accuracy validation and quantum advantage remain unverified.

Upstream source commit: `f5f643c5015461fd8b31a4a14d289adb1374bdbb`. Package namespace, metadata, CLI, and package tests are new; copied circuit modules are unchanged.
