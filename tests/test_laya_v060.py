import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import unittest
from tempfile import TemporaryDirectory

from qcenn_qml.laya_cases import SPLITS, TEACHER, DATASET, WORKFLOWS
from qcenn_qml.laya_pilot_data import cached, digest, split_ids
from qcenn_qml.laya_v060 import Layout, aer_counts, bind, emit_gates, exact, fit, sample

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments/launch_qcenn_laya_v060.py"


class TinyLayout(Layout):
    """Exhaustively simulate the very same gate emitter on a reduced register."""
    def __post_init__(self):
        pass


class Vector:
    def __init__(self, width):
        self.amplitude = np.zeros(2**width)
        self.amplitude[0] = 1.
        self.basis = np.arange(2**width)
        self.measured = {}

    def ry(self, angle, wire):
        lo = self.basis[(self.basis >> wire) & 1 == 0]
        hi = lo + (1 << wire)
        c, s = np.cos(angle / 2), np.sin(angle / 2)
        a, b = self.amplitude[lo], self.amplitude[hi]
        self.amplitude[lo], self.amplitude[hi] = c*a - s*b, s*a + c*b

    def cx(self, control, target):
        self.amplitude = self.amplitude[self.basis ^ (((self.basis >> control) & 1) << target)]

    def measure(self, wires, classical):
        self.measured = dict(zip(wires, classical, strict=True))

    def probabilities(self):
        codes = sum(((self.basis >> w) & 1) << c for w, c in self.measured.items())
        return np.bincount(codes, weights=self.amplitude**2)


class TestLayaPilot(unittest.TestCase):
    def test_gate_equivalence(self):
        for labels in (2, 3, 5, 8, 11, 16):
            with self.subTest(labels=labels):
                self.check_gate_equivalence(labels)

    def check_gate_equivalence(self, labels):
        layout = TinyLayout(9, labels)
        rng = np.random.default_rng(labels)
        memory = rng.uniform(-1.5, 2, layout.width-layout.bits)
        angles = rng.uniform(0, np.pi, (1 << layout.bits)-1)
        sv = Vector(layout.width)
        emit_gates(sv, memory, angles, layout)
        reference = sv.probabilities()
        p = exact(memory, angles, layout)
        np.testing.assert_allclose(p, reference[:labels], atol=2e-14)
        np.testing.assert_allclose(reference[labels:], 0, atol=1e-14)
        q = sample(memory, angles, layout, 40000, rng) / 40000
        np.testing.assert_allclose(p, q, atol=.012)


    @unittest.skipUnless(importlib.util.find_spec("qiskit_aer"), "Qiskit Aer is unavailable")
    def test_full_width_aer(self):
        for width, labels in ((24, 2), (25, 3), (30, 7), (32, 16)):
            with self.subTest(width=width, labels=labels):
                self.check_aer(width, labels)

    def check_aer(self, width, labels):
        from qiskit_aer import AerSimulator
        rng = np.random.default_rng(width)
        layout = Layout(width, labels)
        x = rng.normal(size=64)
        coeff = rng.normal(size=(65, (1 << layout.bits)-1)) * .2
        coeff[-1] += 1
        m, a = bind(x, coeff, layout)
        counts, resources = aer_counts(AerSimulator(method="matrix_product_state", max_parallel_threads=1),
                                      m, a, layout, 4096, width)
        assert resources["width"] == width
        assert resources["operations"]["measure"] == layout.bits
        assert counts.sum() == 4096
        np.testing.assert_allclose(counts / 4096, exact(m, a, layout), atol=.045)


    def test_closed_form_fit_learns_and_width_limits(self):
        rng = np.random.default_rng(42)
        layout = Layout(32, 3)
        x = rng.normal(0, .1, (52, 48))
        template = rng.normal(0, .06, (49, 3))
        template[-1] += 1.4
        y = exact(*bind(x, template, layout), layout)
        coeff = fit(x[:40], y[:40], layout, 1e-5, "cpu")
        predict = exact(*bind(x[40:], coeff, layout), layout)
        assert np.abs(predict - y[40:]).mean() < np.abs(y[:40].mean(0)-y[40:]).mean()
        for width in (23, 33):
            with self.assertRaises(ValueError):
                Layout(width, 3)


    def test_offline_roundtrip(self):
        with TemporaryDirectory() as tmp:
            self.check_roundtrip(Path(tmp))

    def check_roundtrip(self, tmp_path):
        root = tmp_path / "pilot"
        args = [sys.executable, str(SCRIPT), "--device", "cpu", "--threads", "1"]
        subprocess.run(args + ["--root", str(root), "--synthetic", "--qubits", "32", "--aer-contexts", "0"],
                       check=True)
        report = json.loads((root / "report.json").read_text())
        assert report["status"] == "SMOKE_COMPLETE"
        assert report["source"]["teacher"] is None
        ids = report["splits"]
        assert set(ids["train"]["case_ids"]).isdisjoint(ids["test"]["case_ids"])
        request = tmp_path / "request.json"
        request.write_text(json.dumps({"state": {"category": 1}, "questions": {
            "review": {"type": "noul", "instructions": "Review required?"}}}))
        out = subprocess.check_output(args + ["--run", str(root), "--request", str(request)], text=True)
        result = json.loads(out)
        assert result["synthetic_checkpoint"] and sum(result["answers"]["review"]["counts"]) == 1024
        with (root / "model.npz").open("ab") as f:
            f.write(b"x")
        bad = subprocess.run(args + ["--run", str(root), "--request", str(request)], capture_output=True)
        assert bad.returncode and b"checksum" in bad.stderr

    def test_import_verified_v050_rows(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            records, arrays = {}, {}
            for split in SPLITS:
                rec = [{"case": f"{split}-{w}-{i}", "workflow": w, "question": "triage",
                        "type": "choice", "labels": ["a", "b", "c"]} for w in WORKFLOWS for i in range(3)]
                records[split] = rec
                n = len(rec)
                soft = np.tile([.3, .5, .2, 0.], (n, 1))
                for key, arr in dict(whole=np.zeros((n, 32)), case=[r["case"] for r in rec],
                                     gold=soft, teacher=soft, labels=np.ones(n), counts=np.full(n, 3)).items():
                    arrays[split + "_" + key] = arr
            np.savez(root / "data.npz", **arrays)
            (root / "records.json").write_text(json.dumps(records))
            manifest = {"version": "qcenn-laya-v0.50", "synthetic": False, "dataset": DATASET,
                        "dataset_revision": "fixture-revision", "teacher": {"repo": TEACHER, "revision": "fixture"},
                        "encoding": {"features": 32, "blocks": 2, "max_bytes": 4096},
                        "data_sha256": digest(root / "data.npz"), "records_sha256": digest(root / "records.json")}
            (root / "manifest.json").write_text(json.dumps(manifest))
            sets, enc, source = cached(root, (2, 1, 1), 42)
            self.assertEqual(source["mode"], "v050_cache")
            self.assertEqual(enc["features"], 32)
            self.assertEqual([len(sets[s]) for s in SPLITS], [8, 4, 4])
            np.testing.assert_allclose(sets["test"][0].teacher, [.3, .5, .2])
            with (root / "data.npz").open("ab") as f:
                f.write(b"x")
            with self.assertRaisesRegex(ValueError, "checksum"):
                cached(root, (2, 1, 1), 42)

    def test_confirmation_disjoint_from_original_pilot(self):
        rows = [(w, f"{w}-{i}") for w in WORKFLOWS for i in range(100)]
        pilot, _ = split_ids(rows, "test", 8, 20261212, False)
        confirmation, removed = split_ids(rows, "test", 16, 123, True)
        self.assertEqual(len(pilot), 32)
        self.assertEqual(len(confirmation), 64)
        self.assertEqual(set(removed), pilot)
        self.assertFalse(pilot & confirmation)
