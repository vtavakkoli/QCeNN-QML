import math
import numpy as np
import pytest
torch=pytest.importorskip("torch")
from qcenn_qml.qwen35_qmemory import update_block,reference_probability,memory_circuit,decode_readout,affine_expectation

def inputs():
    rng=np.random.default_rng(42)
    k=rng.normal(size=(3,5)); k/=np.linalg.norm(k,axis=1,keepdims=True)
    return k,rng.normal(size=3),-rng.random(3),rng.random(3),rng.normal(size=5)

def reference(k,v,g,b,q):
    s=np.zeros(k.shape[1])
    for key,val,decay,beta in zip(k,v,g,b,strict=True):
        s=np.exp(decay)*s
        s=s+beta*key*(val-key@s)
    return q@s,s

def test_block_algebra_and_anchor():
    k,v,g,b,q=inputs(); scale=1.7
    s=np.zeros(k.shape[1]); anchor=1.
    for key,val,gg,bb in zip(k,v,g,b,strict=True):
        direction,a,u,sigma,vt,alpha=update_block(key,val,gg,bb,scale)
        raw=np.array([direction@s,anchor])
        new=u@np.diag(sigma)@vt@raw
        s=a/alpha*(s-direction*raw[0])+direction*new[0]
        anchor=new[1]
    want,state=reference(k,v,g,b,q)
    np.testing.assert_allclose(s/anchor*scale,state,atol=1e-12)
    assert math.isclose(anchor**2,reference_probability(k,v,g,b,scale),rel_tol=1e-12)

def test_affine_expectation_gradient():
    k,v,g,b,q=inputs()
    k=torch.tensor(k,dtype=torch.float32)[None,None]
    q=torch.tensor(q,dtype=torch.float32)[None,None,None].expand_as(k)
    v=torch.tensor(v,dtype=torch.float32)[None,None,:,None].requires_grad_()
    g=torch.tensor(g,dtype=torch.float32)[None,None]; b=torch.tensor(b,dtype=torch.float32)[None,None]
    y=affine_expectation(q,k,v,g,b)
    want,_=reference(k[0,0].numpy(),v.detach()[0,0,:,0].numpy(),g[0,0].numpy(),b[0,0].numpy(),q[0,0,-1].numpy())
    assert math.isclose(float(y[0,0,-1,0]),want,rel_tol=1e-5,abs_tol=1e-6)
    y.square().sum().backward(); assert torch.isfinite(v.grad).all()

@pytest.mark.parametrize("scale",[.5,2.])
def test_deferred_circuit_exact_amplitudes(scale):
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import Statevector
    k,v,g,b,q=inputs()
    for t in (1,2,3):
        circuit,meta=memory_circuit(k[:t],v[:t],g[:t],b[:t],q,scale=scale,basis="z")
        state=Statevector.from_instruction(circuit.remove_final_measurements(inplace=False)).data
        a=meta["anchor_index"]; p=meta["reference_probability"]
        want,vec=reference(k[:t],v[:t],g[:t],b[:t],q)
        assert abs(state[a])**2==pytest.approx(p,abs=1e-10)
        np.testing.assert_allclose(state[:len(vec)]/state[a]*scale,vec,atol=1e-9)
        x,_=memory_circuit(k[:t],v[:t],g[:t],b[:t],q,scale=scale,basis="x")
        sx=Statevector.from_instruction(x.remove_final_measurements(inplace=False)).data
        got=scale*np.linalg.norm(q)*(abs(sx[0])**2-abs(sx[a])**2)/(2*p)
        assert got==pytest.approx(want,abs=1e-9)

@pytest.mark.parametrize("mode",["deferred","reset"])
def test_aer_signed_readout(mode):
    pytest.importorskip("qiskit_aer")
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    k,v,g,b,q=inputs(); k,v,g,b=k[:2,:2],v[:2],g[:2],b[:2]; q=q[:2]
    x,meta=memory_circuit(k,v,g,b,q,flag_mode=mode)
    z,_=memory_circuit(k,v,g,b,q,basis="z",flag_mode=mode)
    sim=AerSimulator(method="statevector",max_parallel_threads=1)
    shots=32768
    result=sim.run(transpile([x,z],basis_gates=["u","cx","reset"],optimization_level=0),shots=shots,seed_simulator=42).result()
    r=decode_readout(result.get_counts(0),result.get_counts(1),shots,meta)
    want,_=reference(k,v,g,b,q)
    assert abs(r["value"]-want)<=6*r["estimated_standard_error"]+.002
    assert abs(r["reference_zscore"])<6
    assert meta["classical_recurrent_state_updates"]==0


def test_v3_actual_qwen_classes_forward_and_measure(tmp_path):
    pytest.importorskip("transformers")
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    from qcenn_qml.qwen35_hybrid import Bank
    from qcenn_qml.qwen35_final import Calibration
    from qcenn_qml.qwen35_qfull import qfull
    from qcenn_qml.qwen35_qmemory import QMemoryBackend,PersistentMemoryRunner
    from types import SimpleNamespace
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
    ids=torch.tensor([[1,2]])
    def f(): return model(input_ids=ids,use_cache=False).logits
    with qfull(model,bank,cal,QMemoryBackend(block=4)):
        z=f()
        assert z.shape==(1,2,128) and torch.isfinite(z).all()
        z.square().mean().backward()
    assert any(p.grad is not None for p in bank.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in list(bank.parameters())+list(cal.parameters()))
    plan={}
    kw=dict(block=4,memory_layers=(0,),memory_heads=(0,),memory_columns=(0,))
    with torch.inference_mode(), qfull(model,bank,cal,QMemoryBackend(memory_plan=plan,**kw)):
        expected=f()
    assert plan["0"]["circuits"]==4
    pytest.importorskip("qiskit_aer")
    args=SimpleNamespace(threads=1,shots=32768,seed=42,max_circuits=4,
                         memory_scale=1.,min_reference_hits=32,flag_mode="deferred",max_qubits=10)
    r=PersistentMemoryRunner(args,tmp_path)
    b=QMemoryBackend(memory_runner=r,**kw)
    with torch.inference_mode(),qfull(model,bank,cal,b):
        got=f()
    assert torch.isfinite(got).all()
    assert r.stats["circuits"]==4 and r.stats["shots"]==4*args.shots
    assert len(b.memory_errors)==2
    assert all(row["layer"]==0 and row["head"]==0 and row["column"]==0 for row in b.memory_errors)
