"""V6.0 model extension launcher checks without loading the model."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest

EXPERIMENTS=Path(__file__).resolve().parents[1]/"experiments"
sys.path.insert(0,str(EXPERIMENTS))
from launch_qcenn32_v60 import command, validate_kernel_reports, MODELS
sys.path.remove(str(EXPERIMENTS))


def kernel(root,name,circuits):
    p=root/name
    p.mkdir()
    r=dict(version="qcenn32-v6.0-reversible-integer-hybrid",
        status="INTEGER_MATRIX_COMPLETE",kernel_quality_passed=True,
        plan=dict(circuits=circuits,shots=4*circuits),
        resources=dict(circuits=circuits,shots=4*circuits,max_qubits=32))
    (p/"report.json").write_text(json.dumps(r))
    return r,p/"report.json"


def test_kernel_prerequisites(tmp_path):
    r,p=kernel(tmp_path,"B60-integer5",961)
    kernel(tmp_path,"D60-accumulator",432)
    validate_kernel_reports(tmp_path,"5")
    with pytest.raises(ValueError,match="Missing or failed kernel"):
        validate_kernel_reports(tmp_path,"adaptive")
    r["resources"]["shots"]-=1
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError,match="resource accounting"):
        validate_kernel_reports(tmp_path,"5")


def test_combined_model_commands(tmp_path):
    a=SimpleNamespace(sampled_precision="combined",model_device="cuda",
        v3_dir=Path("results/qcenn24-qmemory-v3"),prefix_layers=1,
        threads_per_job=32,seed=20261214,integer_bits="5",integer_block=32,
        lookup_cap=2000000000,integer_shots=4,circuit_cap=15000000,
        shot_cap=100000000000,heldout=False,windows=16,seq_len=8)
    for name in MODELS:
        cmd=command(name,a,tmp_path/name,True)
        def value(flag): return cmd[cmd.index(flag)+1]
        assert value("--integer-bits")=="5"
        assert value("--integer-block")=="32"
        assert value("--critical-shots")=="65536"
        assert json.loads(value("--operator-shots"))["recurrent-qk"]==262144
        assert value("--sample-families")==MODELS[name][0]
        assert value("--integer-families")==MODELS[name][1]
        assert "--plan-only" in cmd


def test_large_pool_dispatch_and_window_seed(tmp_path):
    a=SimpleNamespace(sampled_precision="state",model_device="cuda",
        v3_dir=Path("results/qcenn24-qmemory-v3"),prefix_layers=1,
        threads_per_job=75,batch_circuits=296,seed=20261218,
        integer_bits="5",integer_block=32,lookup_cap=3000000000,
        integer_shots=4,circuit_cap=2000000,shot_cap=400000000000,
        heldout=True,windows=4,seq_len=4,window_seed=20261218)
    cmd=command("H60-full-layer",a,tmp_path/"run",True)
    assert cmd[cmd.index("--compile-workers")+1]=="74"
    assert cmd[cmd.index("--batch-circuits")+1]=="296"
    assert cmd[cmd.index("--window-seed")+1]=="20261218"
