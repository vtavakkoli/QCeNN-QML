"""Independent statevector and measured checks of the V8 terminal token circuit."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from qiskit.quantum_info import Statevector

from qcenn_qml.quantum_token_v800 import QuantumToken
from run_qcenn_v800 import generate, measured


class QuantumTokenTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(81)
        self.model = QuantumToken(torch.randn(12, 6), context=9, controls=2)
        with torch.no_grad():
            for param in self.model.parameters():
                param.normal_(std=0.46)
        self.ids = torch.tensor([[2, 0, 7, 1, 9, 4, 6]])

    def test_all_paths_and_endianness(self):
        model = self.model.bind()
        circuit = model.circuit(self.ids, measure=False)
        # q0 is the MSB of the token and the LSB of a Qiskit basis index.
        state = Statevector.from_instruction(circuit)
        exact = torch.tensor(state.probabilities(qargs=[3, 2, 1, 0]), dtype=torch.float)
        self.assertLess(float(exact[12:].sum()), 1e-12)
        torch.testing.assert_close(model.distribution(self.ids), exact[:12], atol=2e-6, rtol=1e-5)
        ids = self.ids.expand(12, -1)
        torch.testing.assert_close(model(ids, torch.arange(12)).exp(), exact[:12], atol=2e-6, rtol=1e-5)

    def test_actual_measurements(self):
        model = self.model.bind()
        p = model.distribution(self.ids)
        _, trace = measured(model, self.ids, 16384, 19, 1)
        observed = torch.tensor([trace["counts"].get(i, 0)/16384 for i in range(12)])
        self.assertLess(float((observed-p).abs().sum()), 0.06)
        self.assertEqual(trace["accepted_fraction"], 1.)
        self.assertGreater(trace["gates"]["cx"], 0)

    def test_single_shot_uses_only_terminal_bits(self):
        model = self.model.bind()
        with torch.no_grad():
            model.lookup.zero_()
            model.final.zero_()
            model.final[0].fill_(torch.pi)
            model.final[1].fill_(torch.pi)  # Disallowed 11 branch must stay at 10.
            model.final[3].fill_(torch.pi)
        tok = SimpleNamespace(eos_token_id=9, decode=lambda ids: "".join(map(str, ids)))
        args = SimpleNamespace(engine="aer", shots=1, threads=1, seed=7, new_tokens=4)
        with patch("run_qcenn_v800.prompt_ids", return_value=[2, 4, 5]), \
             patch.object(model, "probabilities", side_effect=AssertionError("Classical fallback")):
            result = generate(model, tok, "hello", args)
        self.assertEqual(result["finish"], "eos")
        self.assertEqual(result["trace"][0]["counts"], {9: 1})
        self.assertEqual(result["text"], "")

    def test_full_vocabulary_terminal_only(self):
        model = QuantumToken(torch.randn(49152, 4))
        qc = model.circuit(self.ids)
        self.assertEqual(qc.num_qubits, 16)
        self.assertEqual(qc.num_clbits, 16)
        self.assertEqual([x.operation.name for x in qc.data[-16:]], ["measure"]*16)
        self.assertTrue(all(x.operation.name in {"ry", "ucry", "rz"} for x in qc.data[:-16]))
        self.assertEqual(len(model.distribution(self.ids)), 49152)
        self.assertAlmostEqual(float(model.distribution(self.ids).sum()), 1., places=5)

    def test_padding_order_and_binding(self):
        unbound = self.model.distribution(self.ids)
        self.model.bind()
        padded = torch.nn.functional.pad(self.ids, (2, 0), value=-1)
        torch.testing.assert_close(self.model.distribution(padded), unbound)
        self.assertFalse(torch.allclose(self.model.distribution(self.ids.flip(1)), unbound))
        self.model.train()
        self.assertIsNone(self.model.lookup)
        loss = -self.model(self.ids, torch.tensor([7])).mean()
        loss.backward()
        for param in self.model.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0.)

    def test_longer_position_banks_and_rolling_scores(self):
        from fast_eval_qcenn_v700 import score

        model = QuantumToken(torch.randn(12, 6), context=6, controls=2, recent=12)
        with torch.no_grad():
            model.encoder.normal_(std=.1)
        prefix, answer = [2, 4, 6, 8, 1, 3], [3, 5, 7]
        expected = 0.
        stream = list(prefix)
        for token in answer:
            expected += model.distribution(torch.tensor([stream[-6:]]))[token].log().item()
            stream.append(token)
        tok = SimpleNamespace(encode=lambda *args, **kwargs: answer)
        actual = score(model.bind(), tok, prefix, "answer", 2)
        self.assertAlmostEqual(expected/len(answer), actual, places=5)

    def test_bad_dimensions(self):
        with self.assertRaises(ValueError):
            QuantumToken(torch.randn(13, 4))
        with self.assertRaises(ValueError):
            self.model.inputs(torch.zeros(1, 10, dtype=torch.long))
