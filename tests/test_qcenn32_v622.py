import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_qcenn32_v622 import schedule, rank, guard_reason, VERSION, V621_VERSION


def row(score, clean=.85, noisy=.80, passed=False):
    return {
        "score": score,
        "clean": {"teacher_top1": clean},
        "noisy": {"teacher_top1": noisy},
        "both_gates_pass": passed,
    }


@pytest.mark.parametrize("lr", [5e-5, 1e-4, 1.5e-4, 2e-4, 3e-4, 4e-4, 5e-4, 7.5e-4])
def test_warm_start_lr_schedule(lr):
    values = [schedule(i, 256, lr, lr * .01) for i in range(1, 257)]
    assert values[0] == lr
    assert values[-1] == lr * .01
    assert all(x >= y for x, y in zip(values, values[1:]))
    with pytest.raises(ValueError):
        schedule(1, 1, lr, lr * .01)


def test_validation_gate_precedes_score():
    assert rank(row(.70, passed=True)) < rank(row(.50, passed=False))
    assert rank(row(.60, passed=True)) < rank(row(.70, passed=True))


def test_guard_rolls_back_catastrophic_or_agreement_collapse():
    best = row(.60, .85, .80)
    assert guard_reason(row(20.0, 0.0, 0.0), best)
    assert guard_reason(row(.60, .70, .80), best)
    assert guard_reason(row(float("nan")), best)
    assert guard_reason(row(.59, .84, .79), best) is None


def test_version_lineage_labels():
    assert VERSION == "qcenn32-v6.2.2-warm-refine"
    assert V621_VERSION == "qcenn32-v6.2.1-guarded-lr-sweep"
