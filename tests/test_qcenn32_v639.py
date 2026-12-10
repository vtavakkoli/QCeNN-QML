import numpy as np
import torch
from qcenn_qml.qcoherent_stream_v639 import Config,StreamModel,build_prior,segment,project_output,disjoint_prior_windows

def test_prior_and_segments():
    from qiskit_aer import AerSimulator
    torch.manual_seed(639)
    z=np.random.default_rng(42).integers(16,size=(32,12),dtype=np.uint8)
    keys,logits=build_prior(z,4,4)
    m=StreamModel(Config(bits=4,memory=3,context=8)).double()
    m.bind_prior(keys,logits)
    x=[1,2,3,4,5,6,7,8]; mem=None; recent=list(x); codes=[]; probs=[]
    sim=AerSimulator(method="statevector",max_parallel_threads=1)
    for j in range(4):
        qc,gate,r=segment(m,recent if j==0 else recent[-3:],mem,None if j==0 else len(x)+j-1)
        assert qc.num_qubits==7
        res=sim.run(qc,shots=1).result(); assert res.success
        state=np.asarray(res.data(0)["statevector"]); p=np.sum(abs(state.reshape(16,8))**2,axis=1)
        code=int(p.argmax()); p,mem=project_output(state,3,4,code)
        codes.append(code); probs.append(p); recent.append(code)
    with torch.no_grad(): ref=m(torch.tensor([x]),torch.tensor([codes]),all_probs=True)[0].numpy()
    np.testing.assert_allclose(np.asarray(probs),ref,atol=1e-8,rtol=1e-7)
    a,b,d=[torch.tensor([i]) for i in (8,7,6)]
    assert abs(float(m.prior_probs(a,b,d).sum())-1)<1e-8
    with torch.no_grad(): m.head_memory.zero_()
    torch.testing.assert_close(m.first(torch.tensor([x])),m.prior_probs(a,b,d))
    loss=-m(torch.tensor([x]),torch.tensor([codes])).clamp_min(1e-30).log().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_prior_target_disjointness():
    stream=np.arange(128,dtype=np.uint8)%16
    anchors=np.array([8,24,64])
    windows,positions=disjoint_prior_windows(stream,anchors,4,50,639)
    targets=(anchors[:,None]+np.arange(4)).ravel()
    assert len(positions)==50 and len(np.unique(positions))==50
    assert not np.intersect1d(positions,targets).size
    np.testing.assert_array_equal(windows[:,-1],stream[positions])
    np.testing.assert_array_equal(windows[:,0],stream[positions-3])

def test_adaptive_readout_gradient_and_shape():
    from dataclasses import replace
    cfg=Config(bits=4,memory=3,context=8,tree_depth=3)
    z=np.random.default_rng(42).integers(16,size=(32,12),dtype=np.uint8)
    keys,logits=build_prior(z,4,4)
    q=StreamModel(cfg); c=StreamModel(replace(cfg,kind="classical"))
    assert sum(p.numel() for p in q.parameters())==sum(p.numel() for p in c.parameters())
    x=torch.randint(16,(4,8)); y=torch.randint(16,(4,4))
    for m in (q,c):
        m.bind_prior(keys,logits)
        assert m.head_memory.shape==(cfg.nodes,cfg.memory)
        p=m(x,y,all_probs=True)
        torch.testing.assert_close(p.sum(-1),torch.ones_like(p[...,0]),atol=2e-5,rtol=0)
        loss=-m(x,y).clamp_min(1e-30).log().mean(); loss.backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())
