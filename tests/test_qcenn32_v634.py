import numpy as np
import torch
from qcenn_qml.qcoherent_adaptive import Config,AdaptiveModel,audit
from fast_eval_qcenn32_bytes import evaluate_model,prepare_items,summary,first

def test_adaptive_statevector_and_gradients():
    from qiskit.quantum_info import Statevector
    torch.manual_seed(4)
    for adapt,ent in [(True,True),(False,True),(True,False)]:
        m=AdaptiveModel(Config(2,2,3,2,rank=4,tree_depth=1,adaptive=adapt,entangle=ent)).double()
        # Exercise nonzero transition tables, not only zero initialization.
        with torch.no_grad(): m.trans_node.normal_(0,.1); m.position.normal_(0,.1)
        x=torch.tensor([[0,1,3],[3,2,1]]); y=torch.tensor([[2,3],[1,2]])
        joint=m.joint_batch(x)
        for i in range(2):
            q=m.circuit(x[i].tolist(),measure=False)
            p=Statevector.from_instruction(q).probabilities().reshape(4,4,4).sum(-1).T
            np.testing.assert_allclose(p,joint[i].numpy(),atol=1e-9,rtol=1e-8)
            assert audit(m.circuit(x[i].tolist()),4)["logical_qubits"]==6
        p=m(x,y,all_probs=True); gold=m(x,y)
        torch.testing.assert_close(p.sum(-1),torch.ones_like(p.sum(-1)),atol=1e-8,rtol=0)
        torch.testing.assert_close(p.gather(-1,y[...,None]),gold,atol=1e-8,rtol=1e-8)
        (-gold.log().mean()).backward()
        assert all(torch.isfinite(v.grad).all() for v in m.parameters() if v.grad is not None)
        if adapt and ent: assert all(v.grad is not None for v in m.parameters())

def test_matched_classical_and_first():
    cfg=Config(4,4,4,1,rank=4,tree_depth=2)
    m=AdaptiveModel(cfg)
    from dataclasses import replace
    c=AdaptiveModel(replace(cfg,kind="classical"))
    assert sum(p.numel() for p in m.parameters())==sum(p.numel() for p in c.parameters())
    x=torch.tensor([[1,2,3,4],[4,3,2,1]]); y=torch.tensor([[1,2],[5,6]])
    for model in (m,c):
        model.init_prior(y)
        p=model(x,y,all_probs=True)
        torch.testing.assert_close(p.sum(-1),torch.ones_like(p.sum(-1)),atol=2e-6,rtol=0)
        torch.testing.assert_close(first(model,x),p[:,0])
        torch.testing.assert_close(first(model,x,y[:,0]),p[:,0].gather(-1,y[:,:1]),atol=1e-6,rtol=1e-6)
        (-model(x,y).log().mean()).backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())

def test_eight_bit_aer_exact():
    from qiskit_aer import AerSimulator
    torch.manual_seed(12)
    m=AdaptiveModel(Config(8,2,2,1,rank=4,tree_depth=3)).double()
    with torch.no_grad(): m.trans_node.normal_(0,.08); m.position.normal_(0,.03)
    x=torch.tensor([65,32])
    qc=m.circuit(x.tolist(),measure=False); qc.save_probabilities()
    res=AerSimulator(method="statevector",max_parallel_threads=2).run(qc).result()
    assert res.success
    p=np.asarray(res.data(0)["probabilities"]).reshape(256,256,4).sum(-1).T
    np.testing.assert_allclose(p,m.joint(x).numpy(),atol=2e-9,rtol=1e-7)

def test_fast_eval_diagnostic():
    from qcenn_qml.qcoherent_byte import Config as OldConfig,ByteModel
    torch.manual_seed(42)
    items=[("piqa",{"id":i,"question":q,"choices":["cat","dog"],"gold":i}) for i,q in enumerate(["first question","second query"])]
    for m in (ByteModel(OldConfig(8,2,8,1)),AdaptiveModel(Config(8,2,8,1,rank=4))):
        rows,stats=evaluate_model(m,items,"cpu",8)
        assert len(rows)==2 and summary(rows,"fixed_suffix_letters")["constant_context"]
        assert summary(rows,"question_tail_letters")["unique_encoded_contexts"]==2
        assert stats["unique_target_context_byte_pairs"]>0
