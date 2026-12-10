import numpy as np
import torch
from qcenn_qml.qcoherent_stream_v637 import Config,StreamModel,segment,project_output

def test_independent_conditional_segments():
    from qiskit_aer import AerSimulator
    torch.manual_seed(637)
    m=StreamModel(Config(bits=4,memory=3,context=8)).double()
    x=[1,2,3,4,5,6,7,8]; mem=None; recent=list(x); codes=[]; probs=[]
    sim=AerSimulator(method="statevector",max_parallel_threads=1)
    for j in range(4):
        qc,gate,resources=segment(m,recent if j==0 else recent[-2:],mem,None if j==0 else len(x)+j-1)
        assert qc.num_qubits==7 and resources["memory_resets"]==0
        res=sim.run(qc,shots=1).result(); assert res.success
        state=np.asarray(res.data(0)["statevector"])
        p=np.sum(abs(state.reshape(16,8))**2,axis=1)
        code=int(p.argmax()); p,mem=project_output(state,3,4,code)
        codes.append(code); probs.append(p); recent.append(code)
    with torch.no_grad(): ref=m(torch.tensor([x]),torch.tensor([codes]),all_probs=True)[0].numpy()
    np.testing.assert_allclose(np.asarray(probs),ref,atol=1e-8,rtol=1e-7)

def test_full_width_one_byte():
    m=StreamModel(Config())
    q,g,r=segment(m,[1,2,3,4])
    assert q.num_qubits==g.num_qubits==16 and r["memory_measurements"]==0

def test_training_gradients():
    m=StreamModel(Config(bits=4,memory=3,context=8))
    x=torch.randint(16,(4,8)); y=torch.randint(16,(4,4))
    loss=-m(x,y).clamp_min(1e-30).log().mean(); loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
