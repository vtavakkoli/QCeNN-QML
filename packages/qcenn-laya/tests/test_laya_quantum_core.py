import unittest

import numpy as np
import torch

from qcenn_laya.laya_quantum_core import QuantumCore


class QuantumCoreTest(unittest.TestCase):
    def test_training_and_terminal_aer_for_all_label_counts(self):
        from qiskit_aer import AerSimulator

        torch.manual_seed(55)
        sim = AerSimulator(method="matrix_product_state", max_parallel_threads=1)
        for width, labels in ((24,2),(28,4),(32,6),(24,77)):
            with self.subTest(width=width, labels=labels):
                model = QuantumCore(width, labels)
                x = torch.randn(4, width-model.bits)*.5
                prob = model(x)
                torch.testing.assert_close(prob.sum(1), torch.ones(4))
                (-prob[:, 0].log().mean()).backward()
                for parameter in model.parameters():
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(float(parameter.grad.abs().sum()), 0)
                qc = model.circuit(x[0])
                self.assertEqual(qc.num_qubits, width)
                self.assertEqual([i.operation.name for i in qc.data[-model.bits:]], ["measure"]*model.bits)
                counts = sim.run(qc, shots=4096, seed_simulator=31).result().get_counts()
                actual = np.zeros(labels)
                for key, value in counts.items():
                    actual[int(key, 2)] = value/4096
                self.assertAlmostEqual(actual.sum(), 1)
                np.testing.assert_allclose(actual, prob[0].detach().numpy(), atol=.035)
