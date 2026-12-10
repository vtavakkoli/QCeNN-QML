from concurrent.futures import ProcessPoolExecutor
import importlib.util
import os
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"experiments"), str(ROOT/"src")]
from launch_laya_fast50 import CTX, eval_one, initialize_eval, teacher_batches, summarize
from qcenn_qml.laya_fast50 import (TASKS, cohort, features, fit_family, predict, prediction, teacher_input)


class Fast50Tests(unittest.TestCase):
    def row(self, i, n):
        return dict(id=str(i), question=f"Word {i%4} in example {i}", choices=["word " + str(k) for k in range(n)], gold=i%n)

    def test_matched_models_and_inactive_tree_nodes(self):
        rows = [self.row(i, (2,3,4,10)[i%4]) for i in range(24)]
        fs = [features(r) for r in rows]
        ys = [.85*np.eye(f.count)[r["gold"]] + .15/f.count for r,f in zip(rows,fs)]
        with threadpool_limits(1):
            for quantum in (True, False):
                width, coef, hist = fit_family(fs[:16], ys[:16], fs[16:], ys[16:], [24,32] if quantum else [24], quantum)
                self.assertEqual(len(hist), 6 if quantum else 3)
                for f in fs[16:]:
                    p, _ = predict(f, width, coef, quantum)
                    self.assertTrue(np.all(p>=0))
                    self.assertAlmostEqual(sum(p), 1.)
                    self.assertEqual(len(p), f.count)
        row = rows[0]
        self.assertEqual(teacher_input(row), teacher_input(dict(row, gold=1-row["gold"])))
        self.assertIsNone(prediction([.5,.5]))

    def test_cohorts_and_shards(self):
        rows = [self.row(i, 2) for i in range(100)]
        selected = cohort(rows, "piqa")
        self.assertEqual([r["id"] for r in selected], [str(i) for i in range(50)])
        with self.assertRaises(ValueError):
            cohort(rows[:10], "piqa")
        jobs = [(str(i), i%3+2, "x"*(i+1), {}) for i in range(70)]
        shards = teacher_batches(jobs, 4, 8)
        self.assertEqual(len(shards), 8)
        flat = []
        for shard in shards:
            for batch in shard:
                self.assertEqual(len({j[1] for j in batch}), 1)
                self.assertLessEqual(len(batch),4)
                flat.extend(j[0] for j in batch)
        self.assertCountEqual(flat, [j[0] for j in jobs])

    def test_exact_paired_denominator(self):
        rows = [dict(task=t, id=str(i), choices=2, counts=[1,3], aer_tv=0, gold=1,
                     predictions={"quantum":None, "classical":1, "laya_teacher":1}) for t in TASKS for i in range(50)]
        tasks, ok = summarize(rows, 4)
        self.assertTrue(ok)
        self.assertEqual(tasks["piqa"]["correct"], {"laya_teacher":50, "quantum":0, "classical":50})
        with self.assertRaises(ValueError):
            summarize(rows[1:], 4)

    @unittest.skipUnless(importlib.util.find_spec("qiskit_aer"), "Aer is required for native readout")
    def test_spawned_native_evaluation(self):
        rows = [dict(self.row(i, n), task="ceval") for i, n in enumerate((2, 5, 10))]
        with TemporaryDirectory() as tmp:
            model = Path(tmp)/"model.npz"
            np.savez(model, quantum=np.zeros(513), classical=np.zeros(513), width=32)
            jobs = [(r, features(r), np.ones(len(r["choices"]))/len(r["choices"])) for r in rows]
            mask = sorted(os.sched_getaffinity(0))[:2]
            with ProcessPoolExecutor(2, mp_context=CTX, initializer=initialize_eval,
                                     initargs=(mask, model, 32, 512, 99)) as pool:
                results = list(pool.map(eval_one, jobs))
            for r in results:
                self.assertEqual(sum(r["counts"]), 512)
                self.assertEqual(r["circuit"]["width"], 32)
                self.assertLess(r["aer_tv"], .13)
