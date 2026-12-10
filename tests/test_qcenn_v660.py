import unittest

import torch

from qcenn_qml.quantum_decoder_v650 import QuantumDecoder
from run_qcenn_v660 import MeasuredDecoder, rank, verify_terminal


class TestMeasuredDecoder(unittest.TestCase):
    def test_native_counts_with_vocabulary_boundary(self):
        torch.manual_seed(7)
        model = QuantumDecoder(13, qubits=3, layers=2, depth=2).eval()
        ids = [2, 5]
        runner = MeasuredDecoder(model, threads=1, memory_mb=128)
        counts, resources = runner.counts(ids, 4096, 11)
        self.assertEqual(resources["qubits"], 8)
        self.assertEqual(sum(counts.values()), 4096)
        self.assertTrue(all(0 <= code < 13 for code in counts))
        with torch.no_grad():
            p = model(torch.tensor([ids]), torch.arange(13)[None]).exp()[0]
        self.assertLess(float(sum(abs(counts.get(i, 0)/4096 - p[i]) for i in range(13))/2), .06)

    def test_nonterminal_measurement_and_abstention(self):
        model = QuantumDecoder(13, qubits=3, layers=1, depth=2)
        circuit = model.circuit([0], measure=False)
        with self.assertRaises(ValueError):
            verify_terminal(circuit, model.bits)
        self.assertEqual(rank({1:5, 2:5, 5:90}, [1,2]), (None,[5,5]))
        self.assertEqual(rank({5:100}, [1,2]), (None,[0,0]))
        self.assertEqual(rank({2:3, 5:97}, [1,2]), (1,[0,3]))
