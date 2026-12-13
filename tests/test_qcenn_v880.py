"""Offline regression tests. No Qwen weights, network or benchmark data needed."""
import json
from types import SimpleNamespace
import pytest
import torch

from qcenn_qml.quantum_diffusion_v870 import QuantumDiffusion87
from qcenn_qml.quantum_diffusion_v880 import (
    Reranker, analytic, argmax, combine, measured, windows,
)
import run_qcenn_v880 as worker
from v880_qwen import Reference


class Tokenizer:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=[ord(c) for c in text])


def scorer():
    torch.manual_seed(880)
    return Reranker(QuantumDiffusion87([1, 21, 33], block=3).double(), Tokenizer())


def test_masked_windows_cover_boundaries():
    tokens = list(range(17))
    blocks = list(windows([90], tokens, 3, 32))
    assert len(blocks) == 17
    for i, (history, y, j, gold) in enumerate(blocks):
        assert history == [90]+tokens[:i-i%3]
        assert gold == i and j == i%3 and y[j] == -1
    assert list(windows([], [3], 3, 1))[0] == ([-1], [-1,-1,-1], 0, 3)
    sample = list(windows([], tokens, 3, 5))
    assert len({r[3] for r in sample}) == 5
    with pytest.raises(ValueError):
        list(windows([], [], 3, 5))


def test_disabled_and_bounded_effect():
    scores = [-1., -1.02, -2.]
    cond, neutral = [-4.,-1.,-5.], [-1.,-3.,-4.]
    assert combine(scores, cond, neutral, 0) == scores
    assert combine(scores, neutral, neutral) == scores
    fused = combine(scores, cond, neutral)
    assert argmax(fused) == 1
    assert max(abs(x-y) for x,y in zip(scores, fused)) <= .1
    with pytest.raises(ValueError):
        combine(scores, cond, [])
    with pytest.raises(ValueError):
        combine([0.], [float("nan")], [0.])


def test_native_marginals_against_full_distribution():
    m = scorer().model
    x = torch.tensor([[10, 11], [7, 42]])
    y = torch.tensor([[5, -1, 10], [-1, 4, -1]])
    pos, gold = torch.tensor([1, 2]), torch.tensor([345, 49151])
    p, joint = analytic(m, x, y, pos, gold)
    full = m.full(m(x,y))[torch.arange(2), pos]
    torch.testing.assert_close(joint, full[torch.arange(2), gold])
    for i in range(2):
        for j, shift in enumerate([12,8,4,0]):
            same = (((torch.arange(49152) ^ gold[i]) >> shift) & 15) == 0
            torch.testing.assert_close(p[i,j], full[i,same].sum())


def test_aer_measures_all_output_groups():
    m = scorer().model
    x, y = torch.tensor([[21]]), torch.full((1,3), -1)
    with torch.no_grad():
        for param in m.parameters():
            param.zero_()
        m.prior.fill_(-24)
    p, joint = measured(m, x, y, torch.tensor([0]), torch.tensor([0x0102]), 8, 880, 1)
    assert joint is None
    assert p.tolist() == [[1,0,1,0]]


def test_permutation_and_shuffled_control():
    rank = scorer()
    ans = ["alpha", "beta"]
    a = rank.rank("question", ans, [-1.,-2.], wrong_question="different")
    b = rank.rank("question", ans[::-1], [-2.,-1.], wrong_question="different")
    for key in a["scores"]:
        assert b["scores"][key][::-1] == pytest.approx(a["scores"][key])
    assert a["predictions"]["hybrid"] == 0
    assert a["circuits"] == 0


def test_paired_summary_counts():
    def row(q,h,g):
        return dict(predictions={"qwen":q, "hybrid":h}, gold=g, scores={"qwen":[0,1,2]})
    s = worker.summary([row(0,1,1), row(2,1,2), row(1,2,0), row(0,0,0)])
    assert s["changed"] == 3 and s["gains"] == s["losses"] == 1
    assert s["delta"] == 0 and s["random_choice"] == pytest.approx(1/3)


def test_report_resume_and_mismatch(tmp_path):
    a = SimpleNamespace(device="cpu",precision="fp32",max_context=4096,uncached=False,
                        seed=12345,weight=.1,budget=8,limit=2,restart=False,scoring="continuation")
    items = [dict(id=i,question=q,choices=["first","second"],gold=i)
             for i,q in enumerate(("one","two"))]
    c = dict(checkpoint_sha256="hash")
    def score(i,p,choices):
        assert choices == ["first","second"]
        assert p == items[i]["question"]+"\nAnswer:"
        return [-.2,-.55]
    args = ("piqa",items,{},a,c,scorer())
    rows = worker.evaluate_task(*args, score, tmp_path)
    assert len(rows) == 2
    assert worker.evaluate_task(*args, lambda *args:pytest.fail("recomputed"), tmp_path) == rows
    items[1]["gold"] = 0
    with pytest.raises(ValueError,match="differs"):
        worker.evaluate_task(*args, score, tmp_path)
    assert worker.teacher_choices("piqa",items[0],"letter")[1] == ["A","B"]


def test_cached_reference_scores_include_first_token_and_ignore_padding():
    class Cache:
        def reorder_cache(self, indices):
            assert indices.tolist() == [0,0]
    class Tiny:
        def __call__(self, input_ids, **kwargs):
            logits = torch.nn.functional.one_hot(input_ids, 9).float()*3
            return SimpleNamespace(cache=Cache(), logits=logits[:,-kwargs.get("logits_to_keep",0):])
    r = Reference.__new__(Reference)
    r.model = Tiny()
    r.tokens = lambda text: list(map(int,text))
    r.prefix = lambda prompt:[1,3,7]
    r.max_context, r.device, r.cached = 128, "cpu", True
    options = ["7", "1234537"*7]
    score = r.score("", options)
    assert score[0] > score[1]
    r.cached = False
    assert r.score("", options) == pytest.approx(score,abs=1e-5)
    with pytest.raises(ValueError):
        r.score("",["0"*130])


def test_centered_correction_is_invariant_to_common_shift():
    ref = [-3.0, -3.1]
    shift1 = combine(ref, [-2., -1.], [0., 0.], center=True)
    shift2 = combine(ref, [-32., -31.], [0., 0.], center=True)
    assert shift1 == pytest.approx(shift2)
    assert argmax(shift1) == 1


def test_audit_and_resume_corruption(tmp_path):
    a = SimpleNamespace(device="cpu",precision="fp32",max_context=4096,uncached=False,
                        seed=12345,weight=.1,budget=8,limit=2,restart=False,scoring="letter",
                        output=tmp_path,tasks="piqa",run=tmp_path)
    items = [dict(id=i,question=q,choices=["first","second"],gold=i)
             for i,q in enumerate(("one","two"))]
    config = dict(checkpoint_sha256="hash")
    def score(i, prompt, choices):
        assert prompt.endswith("Reply with only the letter.") and choices == ["A","B"]
        return [-.45,-.35]
    rows = worker.evaluate_task("piqa", items, {}, a, config, scorer(), score, tmp_path)
    s = worker.summary(rows)
    report = dict(status="COMPLETE", identity=worker.describe(a,config), tasks={"piqa":s},
                  requested=["piqa"],limit=2,overall=s,failures={})
    (tmp_path/"report.json").write_text(json.dumps(report))
    worker.audit(tmp_path)
    assert (tmp_path/"summary.csv").exists()
    data = json.loads((tmp_path/"piqa.json").read_text())
    data["rows"][0]["scores"]["hybrid"][0] += .2
    (tmp_path/"piqa.json").write_text(json.dumps(data))
    with pytest.raises(ValueError,match="fusion mismatch"):
        worker.audit(tmp_path)
