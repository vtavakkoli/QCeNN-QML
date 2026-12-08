"""Standalone verification and pipeline tests; no large model required."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import numpy as np
import pytest
import sys

EXPERIMENTS=Path(__file__).resolve().parents[1]/"experiments"
sys.path.insert(0,str(EXPERIMENTS))
from verify_qcenn32_v59 import verify_report
from run_qcenn32_v59_pipeline import stages
sys.path.remove(str(EXPERIMENTS))


def digest(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def fixture(tmp_path):
    z=np.array([[0.,2.,-1.,-2.,-3.],[1.,0.,0.,-1.,-2.]],np.float32)
    ids=np.array([0,1],np.int64)
    log=tmp_path/"logits-0.npz"
    np.savez_compressed(log,measured=z,candidate=z,teacher=z,native=z,input_ids=ids)
    hidden=tmp_path/"hidden-0.npz"
    np.savez_compressed(hidden,**{f"{k}_{i}":np.ones((1,2,3),np.float32)
        for k in ("measured","teacher","expectation") for i in range(24)})
    nll=float(np.log(np.exp(z[0].astype(np.float64)).sum())-2)
    energy=float(np.square(z[0].astype(np.float64)).sum())
    row=dict(window=0,predictions=1,input_ids=ids.tolist(),logits_sha256=digest(log),
        hidden_sha256=digest(hidden),hidden_rmse_vs_expectation={str(i):0. for i in range(24)},
        hidden_rmse_vs_teacher={str(i):0. for i in range(24)})
    summary=dict(predictions=1,delta_nll_vs_teacher=0.)
    for k in ("measured","candidate","teacher","native"):
        row.update({k+"_nll_sum":nll,k+"_target_matches":1})
        summary.update({k+"_nll":nll,k+"_perplexity":math.exp(nll),k+"_next_token_accuracy":1.})
        if k!="measured":
            row.update({k+"_matches":1,k+"_sse":0.,k+"_energy":energy})
            summary.update({k+"_top1":1.,k+"_logit_rmse":0.})
        if k in ("teacher","native"):
            row[k+"_kl_sum"]=0.; summary[k+"_mean_kl_to_measured"]=0.
    key="0:mlp:mlp-test_proj"
    report=dict(version="qcenn32-v5.9-progressive",status="DIAGNOSTIC_PASS",
        quality_gate_passed=True,prefix_hidden_gate_passed=True,physical_qpu=False,
        fully_coherent_model=False,no_classical_target_fallback=True,
        configuration=dict(prefix_layers=1,sample_families=[],shards=1,min_top1=.95,
            max_logit_rmse=.05,max_nll_increase=.05,expected_v3_sha="pinned",
            checkpoint="v3",windows=1,seq_len=2,max_qubits=32),
        identity=dict(v3_sha="pinned",candidate_sha="pinned"),window_ids=[0],
        prefix_max_hidden_rmse=0.,prefix_max_hidden_rmse_vs_teacher=0.,
        rows=[row],summary=summary,
        plan=dict(circuits=1,shots=4,vocabulary=5,by_operator_per_window={key:1},
                  shots_by_operator_per_window={key:4}),
        resources=dict(circuits=1,shots=4,max_qubits=2,layers={"0":{"kinds":{
            "mlp-test_proj":{"circuits":1,"shots":4}}}}))
    path=tmp_path/"report.json"
    path.write_text(json.dumps(report))
    (tmp_path/"measurements.jsonl").write_text(json.dumps(dict(layer=0,kind="mlp-test_proj",
        circuit_index=0,qubits=2,counts={"00":4}))+"\n")
    return path,report


def test_independent_verification(tmp_path):
    path,r=fixture(tmp_path)
    assert verify_report(path,audit=True)["status"]=="VERIFIED"
    with pytest.raises(ValueError):
        verify_report(path,final=True)
    r["resources"]["shots"]=3
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError,match="Resource totals"):
        verify_report(path)


def test_tampered_hidden_tensor(tmp_path):
    path,r=fixture(tmp_path)
    hidden=tmp_path/"hidden-0.npz"
    hidden.write_bytes(b"tampered")
    with pytest.raises(ValueError,match="Hidden file digest"):
        verify_report(path)


def test_pipeline_stage_order():
    s=stages(100)
    assert [x[1] for x in s]==[1,1,2,4,8,12,16,24,24]
    assert s[0][2]!=s[1][2]
    assert all(not x[3] for x in s[:-1]) and s[-1][3]
