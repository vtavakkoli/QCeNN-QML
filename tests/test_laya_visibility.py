"""Small independent checks for the Laya visibility study."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from qcenn_qml.laya_readout import (
    StudyLayout,
    adaptive,
    configurations,
    emit_compact,
    mode,
)
from qcenn_qml.laya_v060 import exact, fit, memory_angles

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments/launch_laya_visibility.py"
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_AER = importlib.util.find_spec("qiskit_aer") is not None


class Visibility(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("scipy"), "scipy missing")
    def test_stopping(self):
        same = np.zeros(1024, dtype=int)
        self.assertEqual(adaptive(same, 3).tolist(), [64, 0, 0])
        tied = adaptive(np.arange(1024) % 2, 2)
        self.assertEqual(tied.sum(), 1024)
        self.assertIsNone(mode(tied))

    @unittest.skipUnless(HAS_AER, "Qiskit missing")
    def test_compact_statevector_including_illegal_labels(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector

        rng = np.random.default_rng(42)
        for k in (2, 3, 5, 8, 11, 16):
            layout = StudyLayout(32, k)
            b = layout.bits
            memory = rng.uniform(-0.3, 0.3, 32 - b)
            angles = rng.uniform(0, np.pi, 2**b - 1)
            qc = QuantumCircuit(b, b)
            emit_compact(qc, memory, angles, layout)
            state = Statevector.from_instruction(qc.remove_final_measurements(inplace=False))
            p = state.probabilities(qargs=list(reversed(range(b))))
            np.testing.assert_allclose(p, np.pad(exact(memory, angles, layout), (0, 2**b - k)), atol=1e-13)
            self.assertEqual(qc.count_ops().get("cx", 0), 2**b - 2)

    @unittest.skipUnless(HAS_TORCH, "PyTorch missing")
    def test_batch_and_bound(self):
        import torch

        from qcenn_qml.laya_visibility import evaluate, train

        torch.set_num_threads(1)
        rng = np.random.default_rng(32)
        x = rng.normal(0, 0.1, (44, 64))
        y = rng.dirichlet(np.ones(5), 44)
        cfg = configurations([8, 24, 32])
        state = train(x[:28], y[:28], x[28:36], y[28:36], cfg, 9, 42, "cpu")
        p, mem, angles, floor, loss = evaluate(x[36:], y[36:], cfg, state, "cpu")
        self.assertTrue(np.all(floor <= loss[: len(cfg)] + 1e-10))
        np.testing.assert_allclose(floor[-1], 0, atol=1e-12)
        for i, (name, width) in enumerate(cfg):
            layout = StudyLayout(width, 5)
            memory = np.concatenate([mem[i, :, j, : len(c)] for j, c in enumerate(layout.cells)], axis=1)
            np.testing.assert_allclose(exact(memory, angles[i], layout), p[i], atol=1e-12)
            if name == "original":
                np.testing.assert_allclose(memory, memory_angles(x[36:], layout))
                expected = fit(x[:28], y[:28], layout, state["ridge"][i], "cpu")
                np.testing.assert_allclose(expected, state["coef"][i], atol=1e-10)
            elif name == "no_parity":
                self.assertFalse(memory.any())
            elif name == "normalized":
                for cell in layout.cells:
                    self.assertLessEqual(np.abs(memory[:, cell]).max(), 1 / np.sqrt(len(cell)))
        if torch.cuda.is_available():
            gpu = train(x[:28], y[:28], x[28:36], y[28:36], cfg, 9, 42, "cuda:0")
            result = evaluate(x[36:], y[36:], cfg, gpu, "cuda:0")
            np.testing.assert_allclose(result[0][:3], p[:3], atol=1e-8)

    @unittest.skipUnless(HAS_TORCH and HAS_AER and sys.platform == "linux", "Linux, Torch and Aer required")
    def test_separate_commands_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"

            def command(phase, *args):
                return subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPT),
                        phase,
                        "--root",
                        str(root),
                        "--cpus",
                        "1",
                        "--gpus",
                        "0",
                        "--aer-workers",
                        "1",
                        *args,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=180,
                )

            run = command(
                "train",
                "--synthetic",
                "--widths",
                "8",
                "24",
                "--steps",
                "2",
                "--seeds",
                "41",
                "--shots",
                "256",
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            model = next((root / "models").glob("*.npz"))
            good = model.read_bytes()
            model.write_bytes(good + b"!")
            self.assertIn("Model checksum mismatch", command("test").stderr)
            model.write_bytes(good)
            check = command("test")
            self.assertEqual(check.returncode, 0, check.stderr)
            result = json.loads((root / "report.json").read_text())
            self.assertEqual(result["status"], "SMOKE_ONLY")
            self.assertEqual(result["actual_shots"], 48 * 256)
            with zipfile.ZipFile(root / "analysis.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertIn("predictions.json", z.namelist())
                self.assertFalse(any(p.startswith("models/") for p in z.namelist()))
