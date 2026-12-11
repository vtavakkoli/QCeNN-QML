import unittest

import numpy as np
import torch
from qiskit.quantum_info import Statevector

from qcenn_qml.quantum_decoder_v650 import QuantumDecoder
from qcenn_qml.quantum_decoder_v680 import ResponseDecoder
from run_qcenn_v660 import ExactDecoder, MeasuredDecoder


class TestResponseDecoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(680)
        self.train = dict(ids=torch.tensor([[0, 0, 2, 1], [1, 2, 3, 5]]),
                          lengths=torch.tensor([2, 4]), gold=torch.tensor([4, 6]))

    def model(self, vocab):
        model = ResponseDecoder.upgrade(QuantumDecoder(vocab, 3, layers=2, depth=2),
                                        self.train, bank_size=8)
        with torch.no_grad():
            model.rotations.normal_(0, 0.3)
        return model

    def test_terminal_distribution_and_clean_boundary_flag(self):
        for vocab in (13, 16, 19):
            model = self.model(vocab).double()
            ids = [2, 1, 3, 5]
            probs = model(torch.tensor([ids]), torch.arange(vocab)[None]).exp().detach().numpy()[0]
            circuit = model.circuit(ids, measure=False)
            wave = Statevector.from_instruction(circuit).data
            states = wave.reshape(1 << model.flag, 1 << model.bits, 1 << model.qubits)
            if model.flag:
                self.assertLess(float(np.sum(abs(states[1]) ** 2)), 1e-10)
            measured = (abs(states[0]) ** 2).sum(1)
            ordered = np.array([measured[int(f"{i:0{model.bits}b}"[::-1], 2)]
                                for i in range(len(measured))])
            np.testing.assert_allclose(ordered[:vocab], probs, atol=1e-8)
            self.assertLess(ordered[vocab:].sum(), 1e-10)

    def test_padding_and_gradients(self):
        model = self.model(19)
        self.assertEqual(model.token_index[0], 0)
        data = self.train
        packed = model(data["ids"], data["gold"][:, None], history_lengths=data["lengths"])
        single = model(data["ids"][:1, -2:], data["gold"][:1, None])
        torch.testing.assert_close(packed[:1], single)
        (-packed.mean()).backward()
        for parameter in model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0)
        self.assertTrue((model.rotations.grad[0] == 0).all())

    def test_ideal_draws_and_aer_counts(self):
        model = self.model(19).eval().freeze_gate_table()
        ids = [2, 1, 3, 5]
        runner = ExactDecoder(model, 1)
        draws, _ = runner.counts(ids, 8192, 17)
        counts, _ = MeasuredDecoder(model, 1, 128).counts(ids, 8192, 19)
        self.assertEqual(sum(draws.values()), 8192)
        self.assertLess(sum(abs(draws.get(i, 0) - counts.get(i, 0)) for i in range(19)) / 16384, .05)


class TestGenerationCheck(unittest.TestCase):
    def test_constant_and_punctuation_responses_are_flagged(self):
        from unittest.mock import Mock, patch
        from refine_qcenn_v660 import generation_check

        tok = Mock(eos_token_id=0)
        data = {"gold": torch.tensor([2, 0] * 4), "ids": torch.arange(8)[:, None],
                "lengths": torch.ones(8, dtype=torch.long)}
        with patch("refine_qcenn_v660.ExactDecoder") as decoder:
            decoder.return_value.counts.return_value = ({0: 1024}, {})
            for result in ("same", ".,."):
                tok.decode.return_value = result
                self.assertIsNotNone(generation_check(None, tok, data, 1)["collapse_reason"])
            tok.decode.side_effect = ["one", "two", "three", "four"]
            self.assertIsNone(generation_check(None, tok, data, 1)["collapse_reason"])
