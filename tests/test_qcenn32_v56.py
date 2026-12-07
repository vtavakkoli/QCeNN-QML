from types import SimpleNamespace
import json
import math
import pytest
import torch
import numpy as np

from qcenn_qml.qcenn32_v56 import (
    VERSION, PrecisionMeasured, V56Backend, block_for, blocks, positive_map,
    shots_for, quality_failures, validate_prior,
)


def settings(**overrides):
    a = dict(shots=16384, dense_shots=65536, critical_shots=8192,
             dense_block=128, moment_block=2, moment_shots=262144,
             operator_blocks={"projection-out_proj": 2},
             operator_shots={"projection-out_proj": 131072},
             prefix_layers=1, experiment="full", product_scale="dyadic")
    a.update(overrides)
    return SimpleNamespace(**a)


def test_policy_precedence():
    a = settings()
    assert shots_for("projection-out_proj", a) == 131072
    assert shots_for("projection-in_proj_qkv", a) == 65536
    assert shots_for("q-moment", a) == 262144
    assert shots_for("recurrent-qk", a) == 8192
    assert shots_for("mlp-sigmoid", a) == 16384
    assert block_for("projection-out_proj", a) == 2
    assert block_for("mlp-up_proj", a) == 128
    assert blocks(5, 2) == 3 and blocks(5, 0) == 1
    assert positive_map('{"foo": 4}') == {"foo": 4}
    for bad in ('{"foo": true}', '{"foo": 0}', '{"foo":1,"foo":2}', '[]'):
        with pytest.raises(ValueError):
            positive_map(bad)


def test_planning_matches_strata_and_blocks():
    a = settings()
    b = V56Backend(precision=a, mode="full", shots=a.shots, seed=1,
                   device="cpu", block=128, planning=True)
    x = torch.arange(10,dtype=torch.float32).reshape(1,2,5)
    w = torch.ones(3,5)
    z = b.linear(0,"projection-out_proj",x,w)
    torch.testing.assert_close(z,x@w.T)
    torch.testing.assert_close(b.moments(0,"normalization","q-moment",x),
                               x.square().mean(-1,keepdim=True))
    assert b.planned["0:projection:projection-out_proj"] == 18
    assert b.planned["0:normalization:q-moment"] == 6
    b.linear(1,"projection-out_proj",x,w)
    assert "1:projection:projection-out_proj" not in b.planned


def test_stratified_moments_preserve_measured_readout():
    x = torch.tensor([[1.,2.,3.,4.,5.],[0.,0.,0.,0.,0.]])
    a = settings()
    def measure(layer,kind,op,jobs):
        assert op == "moment"
        assert [len(j[1]) for j in jobs] == [2,2,1,2,2,1]
        # Deliberately different from native squares: no reference fallback.
        return [{"value": v} for v in [2.,10.,20.,0.,0.,0.]]
    stub = SimpleNamespace(args=a,_parallel=measure)
    y = PrecisionMeasured.moments(stub,0,"q-moment",x,1)
    torch.testing.assert_close(y,torch.tensor([[8.8],[0.]]))
    assert not torch.equal(y,x.square().mean(-1,keepdim=True))


def test_real_stratified_circuits_and_accounting(tmp_path):
    a = settings(threads=2,compile_workers=1,worker_threads=1,worker_chunk=2,
        batch_circuits=4,seed=17,shots=4096,max_qubits=16,max_circuits=100,
        max_total_shots=1000000,value_group=8,softmax_bits=8,softmax_fraction_bits=4,
        max_softmax_qubits=16,resume=False,dense_shots=4096,critical_shots=4096,
        moment_shots=16384,operator_shots={},operator_blocks={})
    m=PrecisionMeasured(a,tmp_path)
    try:
        # Non-power-of-two width and a zero stratum.
        x=torch.tensor([[1.,2.,0.,0.,3.]])
        y=m.moments(0,"q-moment",x,1)
        torch.testing.assert_close(y,x.square().mean(-1,keepdim=True),
                                   rtol=0.03,atol=0.01)
        assert m.stats["circuits"]==3
        assert m.stats["shots"]==3*16384 and a.shots==4096
    finally:
        m.close()


def test_hidden_gate_cannot_be_bypassed():
    assert quality_failures([],0.24,.05)==["prefix hidden-state RMSE"]
    assert quality_failures([],float("nan"),.05)==["prefix hidden-state RMSE"]
    assert quality_failures(["teacher top1"],.03,.05)==["teacher top1"]
    assert quality_failures([],0.05,.05)==[]


def test_prior_gate_and_policy():
    a=settings(prefix_layers=2,checkpoint="v3",expected_v3_sha="v3",
               expected_candidate_sha="v52",min_top1=.95,max_logit_rmse=.05,
               max_nll_increase=.05,max_qubits=32,token_ids="264,3177")
    prior=dict(version=VERSION,status="DIAGNOSTIC_PASS",
               quality_gate_passed=True,prefix_hidden_gate_passed=True,
               configuration={**vars(a),"prefix_layers":1})
    validate_prior(prior,a)
    with pytest.raises(ValueError):
        validate_prior({**prior,"prefix_hidden_gate_passed":False},a)
    with pytest.raises(ValueError):
        validate_prior({**prior,"configuration":{**prior["configuration"],"moment_shots":1}},a)
