import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch
from qiskit.quantum_info import Statevector

from qcenn_qml.quantum_core_v700 import CircuitLM, QuantumCore
from run_qcenn_v700 import examples, generate, prompt_ids, split, teacher_revision


class TinyTokenizer:
    eos_token_id = 2

    def apply_chat_template(self, *args, **kwargs):
        return [4, 5]

    def encode(self, *args, **kwargs):
        return [6, 7]

    def decode(self, ids):
        return str(ids)


class V700Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(700)

    def test_revision_without_private_config_field(self):
        pinned = "a" * 40
        hub = "HuggingFaceTB/SmolLM2-135M-Instruct"
        self.assertEqual(teacher_revision(SimpleNamespace(), hub, pinned), pinned)
        self.assertIsNone(teacher_revision(SimpleNamespace(), hub, "main"))
        self.assertEqual(teacher_revision(SimpleNamespace(_commit_hash=pinned), hub, "main"), pinned)
        with tempfile.TemporaryDirectory() as local:
            self.assertIsNone(teacher_revision(SimpleNamespace(), local, pinned))

    def test_chat_template_requests_flat_ids(self):
        class NewTokenizer(TinyTokenizer):
            def apply_chat_template(self, *args, return_dict=True, **kwargs):
                return {"input_ids": [4, 5]} if return_dict else [4, 5]

        self.assertEqual(prompt_ids(NewTokenizer(), "question"), [4, 5])

    def test_exact_parities_match_independent_statevector(self):
        for cells, width in [(2, 2), (3, 3), (4, 2)]:
            core = QuantumCore(cells, width, layers=3).double()
            x = torch.randn(2, 3, cells, width, dtype=torch.double)
            for i, features in enumerate(core(x)):
                qc = core.circuit(x[i], measure=False)
                probs = Statevector.from_instruction(qc).probabilities_dict()
                torch.testing.assert_close(features, core.from_counts(probs)[0], atol=1e-10, rtol=0.)

    def test_terminal_only_connected_and_width(self):
        core = QuantumCore()
        qc = core.circuit(torch.randn(5, 4, 6))
        self.assertEqual(qc.num_qubits, 24)
        self.assertEqual(qc.num_connected_components(), 1)
        self.assertEqual(qc.count_ops()["measure"], 24)
        self.assertTrue(all(op.operation.name == "measure" for op in qc.data[-24:]))
        self.assertEqual(set(qc.count_ops()), {"ry", "cz", "h", "barrier", "measure"})
        for dims in [(5, 5), (1, 6), (3, 9)]:
            with self.assertRaises(ValueError):
                QuantumCore(*dims)

    def test_gradients_padding_context_and_boundaries(self):
        model = CircuitLM(16, 8, context=4, cells=3, width=2, layers=3)
        x = torch.tensor([[3, 4, 5]])
        torch.testing.assert_close(model(x), model(torch.tensor([[-1, 3, 4, 5]])))
        torch.testing.assert_close(model(torch.tensor([[0, 1, 3, 4, 5]])),
                                   model(torch.tensor([[1, 3, 4, 5]])))
        self.assertFalse(torch.allclose(model(x), model(x.flip(1))))
        model(x).square().sum().backward()
        self.assertIsNone(model.embedding.weight.grad)
        for p in (model.core.theta, model.encoder.weight, model.readout.weight):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
        with patch.object(model.core, "forward", return_value=torch.zeros(1, model.core.features)):
            self.assertEqual(model(x).abs().max(), 0.)

    def test_terminal_counts_and_aer(self):
        core = QuantumCore(3, 2, 2)
        a = torch.randn(1, 3, 3, 2)
        obs, record = core.measured(a[0], 4096, 7, 1)
        self.assertEqual(sum(record["counts"].values()), 4096)
        self.assertEqual(record["operations"]["measure"], 6)
        torch.testing.assert_close(obs, core(a), atol=0.08, rtol=0)
        with self.assertRaises(ValueError):
            core.from_counts({})

    def test_measured_never_calls_analytic_forward(self):
        model = CircuitLM(16, 8, context=3, cells=2, width=2, layers=2)
        cfg = SimpleNamespace(device="cpu", engine="aer", shots=64, threads=1, seed=3, new_tokens=2)
        with patch.object(model.core, "forward", side_effect=AssertionError):
            out = generate(model, TinyTokenizer(), "test", cfg)
        self.assertIn("counts", out["trace"][0])
        with patch.object(model.core, "measured", side_effect=RuntimeError("measurement failed")):
            with self.assertRaisesRegex(RuntimeError, "measurement failed"):
                generate(model, TinyTokenizer(), "test", cfg)

    def test_split_shift_and_truncation(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "data.jsonl"
            data.write_text("\n".join(json.dumps(dict(instruction=q, response="a"))
                                      for q in ["hello", " Hello ", "world"]))
            tr, val = split(data, 1, 1, 7)
            self.assertNotEqual(tr, val)
            with self.assertRaises(ValueError):
                split(data, 2, 1, 7)
        x, y, _ = examples(tr, TinyTokenizer(), 3, 4)
        self.assertEqual(x.tolist(), [[-1, 4, 5], [4, 5, 6], [5, 6, 7]])
        self.assertEqual(y.tolist(), [6, 7, 2])
        self.assertEqual(examples(tr, TinyTokenizer(), 3, 2)[1].tolist(), [6, 7])

    def test_multiscale_context_and_coherent_parity(self):
        from qcenn_qml.quantum_core_v700 import MultiScaleLM

        model = MultiScaleLM(17, 8, context=1024, cells=2, width=3, layers=3).double()
        ids = torch.arange(1024)[None] % 17
        angles = model.angles(ids)
        self.assertEqual(angles.shape[1], 15)
        changed = ids.clone()
        changed[0, 0] = 4
        self.assertFalse(torch.allclose(model(ids), model(changed)))
        padded = torch.nn.functional.pad(ids[:, -21:], (1003, 0), value=-1)
        torch.testing.assert_close(model(padded), model(ids[:, -21:]))
        qc = model.core.circuit(angles[0], measure=False)
        hist = Statevector.from_instruction(qc).probabilities_dict()
        torch.testing.assert_close(model(ids), model.logits(model.core.from_counts(hist)))
