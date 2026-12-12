import unittest

import torch
from qiskit.quantum_info import Statevector

from qcenn_qml.quantum_mlp_v720 import QuantumMLP
from fast_eval_qcenn_v720 import scores


class TestReplacement(unittest.TestCase):
    @torch.no_grad()
    def test_feature_parity_and_fit(self):
        torch.manual_seed(720)
        model = QuantumMLP(48)
        x = torch.randn(512, 48)
        y = torch.sin(x)
        model.fit(x, y, 0.01)
        self.assertLess(float((model(x) - y).square().mean()), float(y.square().mean()))
        a = model.angles(x[:1])
        self.assertEqual(model.core.circuit(a[0]).num_qubits, 24)
        with torch.no_grad():
            from qcenn_qml.quantum_core_v700 import QuantumCore
            model.core = QuantumCore(4, 2, 2)
            a = a[..., :2]
            probs = Statevector.from_instruction(model.core.circuit(a[0], False)).probabilities_dict()
            torch.testing.assert_close(model.core(a), model.core.from_counts(probs), atol=1e-5, rtol=0)

    def test_batched_cache_matches_full_continuations(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        cfg = LlamaConfig(vocab_size=64, hidden_size=48, intermediate_size=96,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
        lm = LlamaForCausalLM(cfg).eval()
        prefix, choices = [4, 7, 8], [[1], [1, 2, 3], [3, 5]]
        for layer in (lm.model.layers[0].mlp, QuantumMLP(48)):
            if isinstance(layer, QuantumMLP):
                layer.directions.normal_(std=0.1)
                layer.weight.normal_(std=0.01)
            lm.model.layers[0].mlp = layer
            actual = scores(lm, prefix, choices)
            for value, answer in zip(actual, choices):
                ids = torch.tensor([prefix+answer[:-1]])
                logits = lm(ids, use_cache=False).logits[0, len(prefix)-1:]
                expected = -torch.nn.functional.cross_entropy(logits, torch.tensor(answer))
                self.assertAlmostEqual(value, expected.item(), places=5)

    def test_quality_gate_and_selection(self):
        import tempfile
        from pathlib import Path
        from run_qcenn_v720 import collapsed
        from run_qcenn_v700 import sha, write
        from study_qcenn_v720 import select
        self.assertTrue(collapsed("The, is,,,,,,,,,,,,,,,,,,,"))
        self.assertTrue(collapsed("abc abc abc abc abc abc"))
        self.assertFalse(collapsed("Vienna is the capital of Austria."))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in [3, 5, 6]:
                folder = root / f"layer-{i}"
                folder.mkdir()
                (folder / "student.pt").write_bytes(b"fixture")
                write(folder/"report.json", dict(eligible=i != 3,
                      checkpoint_sha256=sha(folder/"student.pt"),
                      validation={"quantum":{"kl":i/100}}))
            self.assertEqual(select(root, [3, 5, 6]), root/"layer-5")
            with self.assertRaises(RuntimeError):
                select(root, [3])

    @torch.inference_mode()
    def test_qwen_fit_and_validation(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from run_qcenn_v720 import capture, validation
        cfg = Qwen3Config(vocab_size=80, hidden_size=64, intermediate_size=96, head_dim=16,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
        lm = Qwen3ForCausalLM(cfg).eval()
        original = lm.model.layers[0].mlp
        seq = [(torch.randint(80, (1, 60)), torch.arange(5)) for _ in range(6)]
        x, y = capture(lm, 0, seq, 300)
        self.assertEqual(len(x), 300)
        module = QuantumMLP(64)
        module.fit(x, y, 0.01)
        result = validation(lm, 0, {"native": None, "quantum": module}, seq)
        self.assertIs(lm.model.layers[0].mlp, original)
        self.assertEqual(result["quantum"]["n"], 30)
        self.assertGreaterEqual(result["quantum"]["kl"], 0)
