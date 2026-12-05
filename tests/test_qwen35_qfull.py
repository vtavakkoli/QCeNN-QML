import math
from types import SimpleNamespace
import numpy as np
import pytest
torch=pytest.importorskip("torch")
from qcenn_qml.qwen35_qfull import QFullBackend, NarrowMeasured, real_overlap, qfull, NEW
from qcenn_qml.qwen35_final import Calibration, converted, ExpectationBackend, FAMILIES
from qcenn_qml.qwen35_hybrid import Bank, unit, delta_scan


@pytest.mark.parametrize("a,b",[
    ([1.,-2.,3.],[-4.,1.,-2.]),([0.,0.,0.],[1.,2.,3.]),
    ([-2.],[3.]),([1.,0.,-1.,2.,0.],[0.,3.,1.,-2.,4.]),
    (np.random.default_rng(42).normal(size=128),np.random.default_rng(43).normal(size=128)),
])
def test_explicit_signed_overlap(a,b):
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import Statevector
    qc,scale=real_overlap(a,b,11)
    state=Statevector.from_instruction(qc.remove_final_measurements(inplace=False))
    z=sum(float(p)*(1-2*((i>>(qc.num_qubits-1))&1)) for i,p in enumerate(state.probabilities()))
    assert math.isclose(z*scale,float(np.dot(a,b)),rel_tol=1e-8,abs_tol=1e-8)


def test_primitives_and_convolution():
    b=QFullBackend(block=4)
    x=torch.randn(2,5,7); w=torch.randn(9,7)
    torch.testing.assert_close(b.linear(0,"projection-test",x,w),torch.nn.functional.linear(x,w))
    a=torch.randn(2,5,7); z=torch.randn(1,5,7)
    torch.testing.assert_close(b.pair(0,"rope","test",a,z),(a*z).sum(-1))
    torch.testing.assert_close(b.add(0,"residual","test",a,z),a+z)
    torch.testing.assert_close(b.mul(0,"gates","test",a,z),a*z)
    torch.testing.assert_close(b.function(0,"normalization","test","rsqrt",torch.tensor([.1,1.,2.,100.])),
        torch.rsqrt(torch.tensor([.1,1.,2.,100.])),rtol=.001,atol=.0001)
    conv=torch.nn.Conv1d(5,5,4,padding=3,groups=5,bias=False)
    y=b.delta_conv(0,conv,x,x.shape[-1])
    expected=torch.nn.functional.silu(conv(x)[...,:x.shape[-1]])
    torch.testing.assert_close(y,expected,rtol=.025,atol=.01)


def test_recurrence_fast_explicit_and_backward():
    q=unit(torch.randn(1,2,4,5))/5**.5
    k=unit(torch.randn_like(q)); v=torch.randn(1,2,4,3,requires_grad=True)
    g=-torch.rand(1,2,4); beta=torch.rand(1,2,4)
    fast=QFullBackend(block=4)
    explicit=QFullBackend(block=4,planning=True,measure_families=("recurrence",),measure_layers=(0,))
    a=fast.delta_state(0,q,k,v,g,beta); b=explicit.delta_state(0,q,k,v,g,beta)
    torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
    assert sum(explicit.planned.values())>0
    a.square().mean().backward()
    assert torch.isfinite(v.grad).all()
    noisy=QFullBackend(1048576,1.,42,block=4).delta_state(0,q,k,v.detach(),g,beta)
    assert torch.isfinite(noisy).all()


def test_measured_small_primitives(tmp_path):
    pytest.importorskip("qiskit_aer")
    args=SimpleNamespace(threads=1,shots=32768,seed=42,batch_circuits=4,max_circuits=64,max_qubits=11)
    m=NarrowMeasured(args,tmp_path)
    b=QFullBackend(args.shots,0.,42,block=4,measured=m,measure_families=("projection","gates","normalization"),
                   measure_layers=(0,))
    x=torch.tensor([[.25,-.5,.75,1.,-.125]])
    w=torch.tensor([[.5,.25,-.5,.125,1.],[-.25,.25,.5,-.5,1.]])
    out=b.linear(0,"projection-test",x,w)
    torch.testing.assert_close(out,torch.nn.functional.linear(x,w),rtol=.1,atol=.04)
    prod=b.mul(0,"gates","product",x,x)
    torch.testing.assert_close(prod,x.square(),rtol=.1,atol=.025)
    sig=b.function(0,"gates","sigmoid","sigmoid",x)
    torch.testing.assert_close(sig,x.sigmoid(),rtol=.1,atol=.02)
    ms=b.moments(0,"normalization","moment",x)
    torch.testing.assert_close(ms,x.square().mean(-1,keepdim=True),rtol=.06,atol=.02)
    assert m.stats["circuits"]==sum(b.planned.values())==15
    assert m.stats["shots"]==15*args.shots


def test_actual_qwen_classes_tiny_24_layer_forward():
    pytest.importorskip("transformers")
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    torch.set_num_threads(1); torch.manual_seed(7)
    config=Qwen3_5Config(text_config={
        "vocab_size":128,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":24,
        "num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,
        "linear_key_head_dim":8,"linear_value_head_dim":8,
        "linear_num_key_heads":2,"linear_num_value_heads":4,"max_position_embeddings":128,
        "rope_parameters":{"rope_type":"default","rope_theta":10000.,"partial_rotary_factor":.5,"mrope_section":[1,1,0]},
        "use_cache":False},
        vision_config={"depth":1,"hidden_size":32,"intermediate_size":64,"num_heads":4,
            "out_hidden_size":32,"num_position_embeddings":16,"patch_size":2,"spatial_merge_size":2},
        image_token_id=124,video_token_id=125,vision_start_token_id=126,vision_end_token_id=127)
    config._attn_implementation="eager"
    config.text_config._attn_implementation="eager"
    model=Qwen3_5ForConditionalGeneration(config).eval().requires_grad_(False)
    bank=Bank(model,rank=2); cal=Calibration(model)
    ids=torch.tensor([[1,2,3]])
    def f(): return model(input_ids=ids,use_cache=False).logits
    with torch.no_grad():
        with converted(model,bank,cal,ExpectationBackend(),FAMILIES): v1=f()
        with qfull(model,bank,cal,QFullBackend(families=(),block=4)): ablation=f()
        torch.testing.assert_close(v1,ablation)
        with qfull(model,bank,cal,QFullBackend(block=4)): z=f()
        with qfull(model,bank,cal,QFullBackend(block=4,planning=True,measure_families=NEW,measure_layers=(0,3))): explicit=f()
        assert z.shape==(1,3,128) and torch.isfinite(z).all()
        torch.testing.assert_close(z,explicit,rtol=.01,atol=.002)
    with qfull(model,bank,cal,QFullBackend(block=4)): f().square().mean().backward()
    assert any(p.grad is not None for p in bank.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in list(bank.parameters())+list(cal.parameters()))
