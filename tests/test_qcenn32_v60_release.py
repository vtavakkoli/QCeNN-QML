"""Qualification gates: synthetic reports are not measured model results."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from run_qcenn32_v60_final import validate_report, VERSION, FAMILIES
from launch_qcenn32_v60 import SAMPLED_PRESETS
sys.path.pop(0)


def fixture(profile="quality"):
    state=profile=="quality"
    base=131072 if state else 65536
    v3="f0ebdd5ce5e7bf042886a694ddf139949dd9cc3bc86d0bd0be3ce16c575b4451"
    return dict(version=VERSION,status="DIAGNOSTIC_PASS",quality_gate_passed=True,
        prefix_hidden_gate_passed=True,quality_failures=[],physical_qpu=False,
        fully_coherent_model=False,integer_table_reuse=True,no_classical_target_fallback=True,
        configuration=dict(prefix_layers=1,sample_families=[],shards=1,integer_bits="5",
            integer_block=32 if state else 8,integer_shots=4,integer_families=FAMILIES,
            integer_tolerance=.005,shots=base,critical_shots=base,dense_shots=65536,
            moment_block=32,moment_shots=524288,dense_block=128,operator_blocks={},
            partition_policy="min-bound",shot_allocation="norm",allocation_quantum=16384,
            allocation_floor=.25,allocation_kinds=[],product_scale="dyadic",fused_swiglu=False,
            operator_shots=SAMPLED_PRESETS["state" if state else "combined"][3],
            checkpoint="v3",expected_v3_sha=v3,min_top1=.95,max_logit_rmse=.05,
            max_nll_increase=.05,min_predictions=100,windows=1,seq_len=2,token_ids="264,3177"),
        identity=dict(candidate_sha=v3,v3_sha=v3,model="Qwen/Qwen3.5-0.8B",
            revision="2fc06364715b967f1860aea9cf38778875588b17"),
        plan=dict(circuits=962,shots=3844+base,integer_digit_lookups=100,vocabulary=248320,
                  sampled_circuits=1,sampled_shots=base),
        total_resources=dict(circuits=962,shots=3844+base,integer_digit_lookups=100,max_qubits=32),
        integer_table_resources=dict(circuits=961,shots=3844),
        resources=dict(circuits=1,shots=base),
        rows=[dict(window=0,predictions=1,hidden_rmse_vs_teacher={"0":.02},
                   hidden_rmse_vs_expectation={"0":.02})],
        summary=dict(predictions=1,teacher_top1=1.,candidate_top1=1.,
                     teacher_logit_rmse=.02,candidate_logit_rmse=.02,delta_nll_vs_teacher=-.01),
        prefix_max_hidden_rmse=.02,prefix_max_hidden_rmse_vs_teacher=.02)


@pytest.mark.parametrize("profile",["quality","efficient"])
def test_profile_pass(profile):
    assert validate_report(fixture(profile),profile,1)["predictions"]==1


def test_reject_wrong_profile():
    with pytest.raises(ValueError,match="Integer policy mismatch"):
        validate_report(fixture(),"efficient",1)


@pytest.mark.parametrize("error",[.06,float("nan"),float("inf"),-.01])
def test_hidden_gate(error):
    r=fixture()
    r["rows"][0]["hidden_rmse_vs_teacher"]["0"]=error
    with pytest.raises(ValueError,match="Hidden gate"):
        validate_report(r,"quality",1)


def test_reject_nll_failure():
    r=fixture(); r["summary"]["delta_nll_vs_teacher"]=.051
    with pytest.raises(ValueError,match="NLL gate"):
        validate_report(r,"quality",1)


def test_reject_resource_mismatch():
    r=fixture(); r["total_resources"]["shots"]+=1
    with pytest.raises(ValueError,match="Resource accounting"):
        validate_report(r,"quality",1)


def test_single_layer_cannot_be_final():
    with pytest.raises(ValueError,match="Held-out gate"):
        validate_report(fixture(),"quality",1,True)
