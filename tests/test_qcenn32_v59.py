from types import SimpleNamespace
import pytest
import torch

from qcenn_qml.qcenn32_v59 import (
    VERSION,V59Backend,CASES,F_POLICY,G_POLICY,STATE_TARGETS,
    hidden_gate,finite_summary,validate_prior,shots_for)


def settings(case="G59-combined-replica",**overrides):
    p=CASES[case][0]
    a=dict(shots=p[0],dense_shots=p[1],critical_shots=p[2],
           dense_block=p[3],moment_block=p[4],moment_shots=p[5],
           operator_shots=dict(p[6]),operator_blocks=dict(p[7]),
           prefix_layers=2,experiment="full",product_scale="dyadic",
           sample_families=[],partition_policy="min-bound",fused_swiglu=False,
           shot_allocation="norm",allocation_quantum=16384,
           allocation_floor=.25,allocation_kinds=[],checkpoint="v3",
           expected_v3_sha="v3",expected_candidate_sha="v52",
           min_top1=.95,max_logit_rmse=.05,max_nll_increase=.05,
           max_qubits=32,token_ids="264,3177")
    a.update(overrides)
    return SimpleNamespace(**a)


def report(a):
    return dict(version=VERSION,status="DIAGNOSTIC_PASS",
        quality_gate_passed=True,prefix_hidden_gate_passed=True,
        isolation_diagnostic=False,generalization_sample_size_gate=False,
        prefix_max_hidden_rmse=.039,prefix_max_hidden_rmse_vs_teacher=.038,
        summary=dict(candidate_top1=1.,teacher_top1=1.,
            candidate_logit_rmse=.03,teacher_logit_rmse=.03,delta_nll_vs_teacher=-.01),
        plan=dict(circuits=543544,shots=93817667584),
        resources=dict(circuits=543544,shots=93817667584),
        configuration={**vars(a),"prefix_layers":1})


def test_replicated_policies():
    f=settings("F59-state-replica"); g=settings()
    assert f.shots==f.critical_shots==131072
    assert g.shots==g.critical_shots==65536
    assert shots_for("projection-in_proj_qkv",g)==131072
    assert shots_for("projection-in_proj_qkv",f)==65536
    assert shots_for("mlp-down_proj",g)==524288
    assert shots_for("input_layernorm-moment",g)==524288
    h=settings("H59-targeted-state")
    i=settings("I59-economy")
    assert shots_for("adapter-out-adapt-a",h)==1048576
    assert shots_for("q-divide-step",h)==131072
    assert shots_for("mlp-down_proj",i)==393216
    assert shots_for("projection-out_proj",i)==393216
    assert g.operator_shots["mlp-down_proj"]==524288


@pytest.mark.parametrize("a,b,ok",[(.03,.04,True),(.05,.05,True),
    (.03,.06,False),(.06,.03,False),(float("nan"),.01,False),
    (.01,float("inf"),False),(-.01,.01,False),(None,.01,False)])
def test_dual_hidden_gate(a,b,ok):
    assert hidden_gate(a,b,.05) is ok


def test_output_gate_nonfinite():
    a=settings()
    r=report(a)
    assert finite_summary(r["summary"])
    assert not finite_summary({})
    r["summary"]["teacher_top1"]=float("nan")
    assert not finite_summary(r["summary"])


def test_compatible_predecessor():
    a=settings()
    r=report(a)
    validate_prior(r,a)
    for k,v in [("prefix_max_hidden_rmse_vs_teacher",.051),
                ("version","qcenn32-v5.8-variance-allocation"),
                ("quality_gate_passed",False),("isolation_diagnostic",True),
                ("resources",{"circuits":1,"shots":1})]:
        with pytest.raises(ValueError):
            validate_prior({**r,k:v},a)
    with pytest.raises(ValueError):
        validate_prior(r,settings("F59-state-replica"))
    with pytest.raises(ValueError):
        validate_prior(r,settings(prefix_layers=4))


def test_progressive_planning():
    a=settings()
    b=V59Backend(precision=a,mode="full",shots=a.shots,seed=59,
                 device="cpu",block=128,planning=True)
    x=torch.ones(2,5); w=torch.ones(3,5)
    for i in range(3):
        torch.testing.assert_close(b.linear(i,"projection-test",x,w),x@w.T)
    assert b.planned["0:projection:projection-test"]==6
    assert b.planned["1:projection:projection-test"]==6
    assert "2:projection:projection-test" not in b.planned
