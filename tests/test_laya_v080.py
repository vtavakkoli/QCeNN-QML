"""Offline regression and evidence-boundary tests for the structured Laya runner."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from qcenn_qml.laya_readout import StudyLayout
from qcenn_qml.laya_structured import invoice_relations, structured, views
from qcenn_qml.laya_v060 import exact

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments/launch_laya_v080.py"
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_AER = importlib.util.find_spec("qiskit_aer") is not None


class Structured(unittest.TestCase):
    def test_numeric(self):
        state = dict(
            invoice=dict(
                total_usd=100.0, currency="USD", id="B", lines=[dict(qty=2, unit_usd=50.0, total_usd=100.0)]
            ),
            purchase_order=dict(total_usd=100.0, lines=[dict(qty=2, unit_usd=50.0)]),
            delivery=dict(received_qty=1),
            vendor_history=dict(prior_invoice_ids=["B"]),
            payment=dict(days_until_due=-1),
        )
        f = invoice_relations(state)
        self.assertEqual(f["duplicate_id"], 1)
        self.assertEqual(f["billed_received:sign=1"], 1)
        self.assertEqual(f["total:sign=0"], 1)
        state["invoice"]["total_usd"] = 103.0
        self.assertEqual(invoice_relations(state)["total:abs_gt_0.01"], 1)
        state["invoice"]["currency"] = "EUR"
        self.assertNotIn("total:abs_gt_0.01", invoice_relations(state))

    def test_paths_and_question(self):
        q = dict(instructions="Was a refund requested?", criteria={"yes": "refund", "no": "status"})
        state = dict(thread=[dict(role="customer", text="refund requested")], account=dict(tier="pro"))
        a = structured(state, q, "customer_service")
        b = structured(dict(reversed(list(state.items()))), q, "customer_service")
        for i, j in zip(a, b, strict=True):
            np.testing.assert_array_equal(i, j)
        other = structured(state, dict(instructions="What is the status?"), "customer_service")
        self.assertFalse(np.array_equal(a[1], other[1]))
        state["thread"][0]["role"] = "agent"
        self.assertFalse(np.array_equal(a[0], structured(state, q, "customer_service")[0]))
        packed = np.zeros((2, 4096 + 1792), np.float32)
        sizes = dict(views(packed, [1024, 2048, 4096]))
        for n in (1024, 2048, 4096):
            self.assertEqual(sizes["full_" + str(n)].shape, (2, n + 1792))
            self.assertTrue(np.isfinite(sizes["full_" + str(n)]).all())

    @unittest.skipUnless(HAS_TORCH, "PyTorch missing")
    def test_dual_solver_and_readout(self):
        import torch

        from qcenn_qml.laya_v080 import evaluate, fit, ridge
        from qcenn_qml.laya_visibility import branches
        from qcenn_qml.laya_visibility import ridge as reference

        torch.set_num_threads(1)
        rng = np.random.default_rng(411)
        x = rng.normal(0, 0.01, (34, 256))
        y = rng.dirichlet(np.ones(5), 34)
        r, m = branches(torch.from_numpy(y))
        vis = torch.from_numpy(rng.uniform(0.5, 1.0, (3, 34, r.shape[-1])))
        args = torch.from_numpy(x), r, m, vis, 0.1
        torch.testing.assert_close(ridge(*args), reference(*args), rtol=1.0e-10, atol=1.0e-10)
        features = dict(
            old=x, packed=rng.normal(0, 0.01, (34, 2816)), semantic=rng.normal(0, 0.01, (34, 384))
        )
        cfg = dict(sizes=[1024], widths=[8, 24], steps=9)
        for device in ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]:
            state, meta = fit(features, y, np.arange(34) >= 26, cfg, 41, device)
            z = evaluate(features, y, cfg, state, meta, device)
            self.assertIn("minilm_classical", z["names"])
            idx = z["names"].tolist().index("nonlinear_parity")
            self.assertTrue(np.all(z["floor"] <= z["kl"][idx] + 1.0e-10))
            layout = StudyLayout(z["width"], 5)
            memory = np.concatenate([z["memory"][:, i, : len(c)] for i, c in enumerate(layout.cells)], axis=1)
            np.testing.assert_allclose(
                z["probabilities"][idx], exact(memory, z["angles"], layout), atol=1.0e-10
            )
            other = evaluate(features, y[::-1].copy(), cfg, state, meta, device)
            np.testing.assert_array_equal(z["probabilities"], other["probabilities"])
            self.assertEqual(state["out"].shape, (3, 64, 7))

    @unittest.skipUnless(HAS_TORCH and HAS_AER and sys.platform == "linux", "Linux, PyTorch and Aer required")
    def test_freeze_and_feature_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "v080"

            def call(phase, *args):
                return subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPT),
                        phase,
                        "--root",
                        str(root),
                        "--gpus",
                        "0",
                        "--cpus",
                        "1",
                        "--aer-workers",
                        "1",
                        *args,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=180,
                )

            t = call(
                "train",
                "--synthetic",
                "--sizes",
                "1024",
                "--widths",
                "8",
                "--seeds",
                "41",
                "--steps",
                "2",
                "--shots",
                "256",
            )
            self.assertEqual(t.returncode, 0, t.stderr)
            manifest = json.loads((root / "freeze.json").read_text())
            self.assertEqual(manifest["features"]["joined"], 120)
            split = manifest["splits"]
            self.assertFalse(set(split["development"]) & set(split["test"]))
            f = root / "features" / "test-q0.npz"
            raw = f.read_bytes()
            f.write_bytes(raw + b"!")
            self.assertIn("Feature checksum mismatch", call("test").stderr)
            f.write_bytes(raw)
            t = call("test")
            self.assertEqual(t.returncode, 0, t.stderr)
            r = json.loads((root / "report.json").read_text())
            self.assertEqual(r["status"], "SMOKE_ONLY")
            self.assertEqual(r["actual_shots"], 48 * 256)
            self.assertIn("nonlinear_no_parity", r["parity_minus_control_kl"]["41"])
            with zipfile.ZipFile(root / "analysis.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertFalse(any(n.startswith(("features/", "models/", "data/")) for n in z.namelist()))
