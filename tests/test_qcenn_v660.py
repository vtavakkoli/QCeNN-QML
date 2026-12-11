from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from qcenn_qml.quantum_decoder_v650 import QuantumDecoder
from refine_qcenn_v660 import RESPONSE_VERSION, eligible, refine, response_targets
from run_qcenn_v650 import VERSION as CACHE_VERSION, dump, read, restore, save, sha
from run_qcenn_v660 import ExactDecoder, MeasuredDecoder, evaluate_items, generate, rank, verify_terminal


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
        exact = ExactDecoder(model, threads=1)
        draws, _ = exact.counts(ids, 4096, 11)
        self.assertEqual(sum(draws.values()), 4096)
        self.assertTrue(all(0 <= code < 13 for code in draws))
        self.assertEqual(exact.counts(ids, 4096, 11)[0], draws)
        self.assertLess(sum(abs(draws.get(i, 0)/4096 - counts.get(i, 0)/4096) for i in range(13))/2, .06)

    def test_nonterminal_measurement_and_abstention(self):
        model = QuantumDecoder(13, qubits=3, layers=1, depth=2)
        circuit = model.circuit([0], measure=False)
        with self.assertRaises(ValueError):
            verify_terminal(circuit, model.bits)
        self.assertEqual(rank({1:5, 2:5, 5:90}, [1,2]), (None,[5,5]))
        self.assertEqual(rank({5:100}, [1,2]), (None,[0,0]))
        self.assertEqual(rank({2:3, 5:97}, [1,2]), (1,[0,3]))

    def test_terminal_readout_requires_reversed_token_wire_order(self):
        model = QuantumDecoder(13, qubits=3, layers=1, depth=2)
        circuit = model.circuit([0], measure=False)
        from qiskit import ClassicalRegister
        circuit.add_register(ClassicalRegister(model.bits))
        circuit.measure(range(model.qubits, model.qubits + model.bits), range(model.bits))
        with self.assertRaisesRegex(ValueError, "mapping"):
            verify_terminal(circuit, model.bits, first_output=model.qubits)


class TestDecoding(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        run = Path(temp.name)
        dump(run / "selection.json", {"test": True})
        self.args = SimpleNamespace(run=run, prompt="test", seed=1, new_tokens=4, shots=100, engine="aer",
                                    decode="chat", min_new_tokens=2, top_k=8, temperature=0.8,
                                    trace_output=run / "trace.json")
        self.tok = Mock(eos_token_id=12, all_special_ids=[11, 12])
        self.tok.decode.side_effect = lambda ids, skip_special_tokens: "".join(
            str(i) for i in ids if not skip_special_tokens or i not in (11, 12)
        )
        self.decoder = Mock(backend={"device": "CPU"}, model=SimpleNamespace(vocab=13))

    @patch("run_qcenn_v660.chat", return_value=[2, 1, 3])
    def test_eos_floor_and_control_token_filter_use_only_measured_ids(self, chat):
        self.decoder.counts.side_effect = [({11: 76, 12: 13, 4: 11}, {}),
                                           ({12: 90, 8: 10}, {}), ({12: 100}, {})]
        report = generate(self.args, self.decoder, self.tok, 2, 2)
        self.assertEqual(report["output_ids"], [4, 8])
        self.assertEqual(report["finish"], "eos")
        self.assertEqual(report["total_shots"], 300)
        histories = [call.args[0] for call in self.decoder.counts.call_args_list]
        self.assertEqual(histories, [[1, 3], [3, 4], [4, 8]])
        trace = read(self.args.trace_output)["trace"]
        self.assertEqual(trace[0]["eos_probability"], 0.13)
        self.assertEqual(trace[0]["blocked_shots"], 89)
        self.assertFalse(trace[-1]["eos_blocked"])

    @patch("run_qcenn_v660.chat", return_value=[9])
    def test_raw_early_eos_and_empty_chat_support(self, chat):
        self.decoder.counts.return_value = ({12: 100}, {})
        self.assertEqual(generate(self.args, self.decoder, self.tok, 2, 2)["finish"], "no_eligible_token")
        self.args.decode = "raw"
        self.assertEqual(generate(self.args, self.decoder, self.tok, 2, 2)["finish"], "eos")

    @patch("run_qcenn_v660.chat", return_value=[9])
    def test_exact_generation_counts_draws_as_simulation(self, chat):
        self.args.engine = "exact"
        self.args.decode = "raw"
        self.decoder.counts.return_value = ({12: 100}, {})
        report = generate(self.args, self.decoder, self.tok, 2, 2)
        self.assertEqual(report["total_shots"], 0)
        self.assertEqual(report["circuits"], 0)
        self.assertEqual(report["total_draws"], 100)
        self.assertEqual(report["trace"][0]["draw_counts"], {12: 100})

    @patch("run_qcenn_v660.letter_tokens", return_value=([1, 3], [4, 8]))
    def test_evaluation_resumes_partial_rows_and_rejects_mismatched_budget(self, tokens):
        args = self.args
        args.task, args.limit, args.output, args.resume = "piqa", 2, args.run, False
        items = [{"id": i, "question": str(i), "choices": ["A", "B"], "gold": i} for i in range(2)]
        prompt = Mock(return_value="test")
        self.decoder.counts.side_effect = [({4: 70, 8: 20, 12: 10}, {}), RuntimeError("interrupted")]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            evaluate_items(args, self.decoder, self.tok, 2, items, {}, prompt)
        args.resume = True
        self.decoder.counts.side_effect = [({4: 20, 8: 70, 12: 10}, {})]
        evaluate_items(args, self.decoder, self.tok, 2, items, {}, prompt)
        self.assertEqual(self.decoder.counts.call_args.args[-1], 2)
        self.assertEqual(read(args.output / "report.json")["accuracy"], 1.0)
        args.shots = 200
        with self.assertRaisesRegex(ValueError, "does not match"):
            evaluate_items(args, self.decoder, self.tok, 2, items, {}, prompt)

    @patch("run_qcenn_v660.chat", return_value=[9])
    @patch("run_qcenn_v660.letter_tokens", return_value=([1, 3], [4, 8]))
    def test_exact_evaluation_ranks_continuations_with_rare_letter_tokens(self, tokens, chat):
        args = self.args
        args.task, args.limit, args.output, args.resume, args.engine = "piqa", 1, args.run, False, "exact"
        items = [{"id": 0, "question": "test", "choices": ["solution one", "solution two"], "gold": 1}]
        self.tok.encode.side_effect = [[5, 6], [7, 8]]
        self.decoder.continuation_scores.return_value = [-4.0, -2.0]
        self.decoder.letter_probabilities.return_value = [0.00001, 0.000002]
        evaluate_items(args, self.decoder, self.tok, 2, items, {}, Mock(return_value="test"))
        report = read(args.output / "report.json")
        self.assertEqual(report["accuracy"], 1.0)
        self.assertEqual(report["coverage"], 1.0)
        self.assertEqual(report["shots"], 0)
        self.assertAlmostEqual(report["mean_answer_letter_probability"], 0.000012)
        self.decoder.counts.assert_not_called()


class TestRefinement(unittest.TestCase):
    def test_short_prefixes_train_reply_openings_without_padding_gates(self):
        context = 4
        data = response_targets([{"ids": [2, 1, 6, 8, 0], "start": 1}],
                                context=context, vocab=13, opening_tokens=1)
        self.assertEqual(data["gold"].tolist(), [6, 8, 0])
        self.assertEqual(data["lengths"].tolist(), [2, 3, 4])
        self.assertEqual(data["opening"].tolist(), [True, False, False])
        torch.manual_seed(7)
        model = QuantumDecoder(13, qubits=3, layers=2, depth=2).eval()
        with torch.no_grad():
            packed = model(data["ids"], data["gold"][:, None], history_lengths=data["lengths"])
            for idx, n in enumerate(data["lengths"].tolist()):
                direct = model(data["ids"][idx:idx + 1, -n:], data["gold"][idx:idx + 1, None])
                torch.testing.assert_close(packed[idx:idx + 1], direct, atol=1e-6, rtol=0)

    def test_train_and_restore_selected_independent_checkpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            base, cache, out = (root / name for name in ("base", "cache", "out"))
            for path in (base, cache):
                (path / "tokenizer").mkdir(parents=True)
                for name in ("tokenizer.json", "tokenizer_config.json"):
                    dump(path / "tokenizer" / name, {})
            model = QuantumDecoder(13, qubits=3, layers=24, depth=4)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
                model.bias.fill_(0.65)
            checkpoint = base / "weights" / "quantum-only.pt"
            checkpoint.parent.mkdir()
            save(checkpoint, model.state_dict())
            dump(base / "cache.json", {"context": 2, "vocab": 13, "cache_sha256": "old"})
            dump(base / "selection.json", {"name": "weights", "qubits": 3, "cache_sha256": "old",
                 "checkpoint_sha256": sha(checkpoint), "stages": [{"teacher_bridge": i < 25} for i in range(26)]})
            split = {"ids": torch.tensor([[2, 1]] * 8), "gold": torch.tensor([6, 6, 6, 0] * 2),
                     "bridge": torch.empty(8, 25, 2, 3), "teacher": torch.empty(8, 1),
                     "weights": torch.empty(8, 1)}
            save(cache / "cache.pt", {"train": split, "validation": split})
            dump(cache / "cache.json", {"version": CACHE_VERSION, "context": 2, "vocab": 13,
                 "max_memory": 3, "topk": 1, "cache_sha256": sha(cache / "cache.pt"),
                 "eos_id": 0, "eos_target_fraction": {"train": .25, "validation": .25},
                 "target_sampling": "all eligible assistant tokens", "dataset": {"fixture": True}})
            args = SimpleNamespace(base=base, cache=cache, output=out, device="cpu", threads=1,
                                   steps=10, batch=8, eval_interval=5, lr=.02, eos_weight=.25,
                                   min_nll_gain=.0001, seed=661)
            report = refine(args)
            self.assertEqual(report["status"], "VALIDATION_PASSED")
            self.assertTrue(eligible(report["best"], report["baseline"], args.min_nll_gain))
            self.assertFalse(eligible(report["best"], report["baseline"], 1000))
            restored, meta = restore(out, "cpu")
            self.assertIsNotNone(restored.bound_token_angles)
            self.assertEqual(meta["context"], 2)
            self.assertEqual(sha(checkpoint), report["base_checkpoint_sha256"])
            response_data = response_targets([{"ids": [2, 1, 6, 6, 6, 0], "start": 1}] * 2,
                                             context=4, vocab=13, opening_tokens=2)
            response_meta = dict(version=RESPONSE_VERSION, vocab=13, context=4, dataset={"fixture": True},
                                 target_sampling="all assistant tokens",
                                 eos_target_fraction={"train": .25, "validation": .25})
            args.cache, args.output, args.opening_tokens, args.opening_weight = None, root / "reply", 2, 3
            with patch("refine_qcenn_v660.load_response_data", return_value=(
                    response_meta, {"train": response_data, "validation": response_data}, 0)):
                reply_report = refine(args)
            self.assertEqual(reply_report["status"], "VALIDATION_PASSED")
            self.assertLess(reply_report["best"]["opening_nll"], reply_report["baseline"]["opening_nll"])
            self.assertEqual(restore(args.output, "cpu")[1]["context"], 4)
