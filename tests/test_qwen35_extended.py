import numpy as np
import pytest
torch=pytest.importorskip("torch")
from qcenn_qml.qwen35_extended import rms_circuit,decode_rms,parse_layers
from qcenn_qml.qwen35_measured import overlap_circuit
from qcenn_qml.qwen35_hybrid import delta_scan,unit


@pytest.mark.parametrize("x",[[0.,0.],[-1.,2.,3.],[1.,-1.,1.,-1.]])
def test_rms_probability(x):
    from qiskit.quantum_info import Statevector
    qc,s=rms_circuit(x)
    p=Statevector.from_instruction(qc.remove_final_measurements(inplace=False)).probabilities([qc.num_qubits-1])
    assert p[1]*s*s==pytest.approx(np.mean(np.square(x)),abs=1e-10)


def test_rms_measured():
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    qc,s=rms_circuit([-1.,2.,3.])
    sim=AerSimulator(method="statevector")
    counts=sim.run(transpile(qc,sim),shots=65536,seed_simulator=42).result().get_counts()
    assert decode_rms(counts,65536,s)==pytest.approx(14/3,abs=.08)


def test_state_innovation_algebra():
    torch.manual_seed(42)
    q=unit(torch.randn(1,2,4,5))/5**.5
    k=unit(torch.randn_like(q)); v=torch.randn(1,2,4,3)
    g=-torch.rand(1,2,4); beta=torch.rand(1,2,4)
    want,_=delta_scan(q,k,v,g,beta)
    u=torch.zeros_like(v); y=torch.zeros_like(v); c=g.cumsum(-1)
    qk=q@k.transpose(-1,-2); kk=k@k.transpose(-1,-2)
    for i in range(4):
        for h in range(2):
            decay=(c[0,h,i]-c[0,h,:i]).exp()
            a=torch.cat((beta[0,h,i:i+1],-beta[0,h,i]*decay*kk[0,h,i,:i]))
            b=torch.cat((v[0,h,i:i+1],u[0,h,:i]),dim=0)
            u[0,h,i]=a@b
            y[0,h,i]=((c[0,h,i]-c[0,h,:i+1]).exp()*qk[0,h,i,:i+1])@u[0,h,:i+1]
    torch.testing.assert_close(y,want,rtol=2e-5,atol=2e-6)


def test_limits():
    with pytest.raises(ValueError): parse_layers("0,0")
    with pytest.raises(RuntimeError): decode_rms({"1":1},2,1.)


@pytest.mark.parametrize("g,u,gs,us",[(-1.,2.,3.,4.),(2.,-3.,3.,4.),(0.,2.,0.,4.)])
def test_swiglu_circuit_expectation(g,u,gs,us):
    from qcenn_qml.qwen35_extended import swiglu_circuit
    from qiskit.quantum_info import Statevector
    qc,code,_=swiglu_circuit(g,u,gs,us)
    probs=Statevector.from_instruction(qc.remove_final_measurements(inplace=False)).probabilities([8,9,10])
    value=gs*us*sum(p*(1-2*((i>>1)&1))*(1-2*((i>>2)&1)) for i,p in enumerate(probs) if i&1)
    expected=g*u/(1+np.exp(-(code-128)/16))
    assert value==pytest.approx(expected,abs=1e-10)


def test_swiglu_shots():
    from qcenn_qml.qwen35_extended import swiglu_circuit,decode_swiglu
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    qc,_,_=swiglu_circuit(-1.,2.,2.,2.)
    sim=AerSimulator(method="statevector")
    counts=sim.run(transpile(qc,sim),shots=65536,seed_simulator=42).result().get_counts()
    assert decode_swiglu(counts,65536,2.,2.)==pytest.approx(-2/(1+np.exp(1)),abs=.08)


def test_measured_delta_hook_exact_oracle():
    """Only this test supplies exact dots, to validate the backend orchestration."""
    from qcenn_qml.qwen35_extended import ExtendedBackend
    class TestBackend:
        def __init__(self): self.calls={}
        def hit(self,name): pass
        def compare(self,*args): pass
        def measure(self,layer,kind,pairs):
            self.calls[kind]=self.calls.get(kind,0)+len(pairs)
            return [float(np.dot(a,b)) for _,a,b in pairs]
    torch.manual_seed(42)
    q=unit(torch.randn(1,2,4,5))/5**.5
    k=unit(torch.randn_like(q)); v=torch.randn(1,2,4,3)
    g=-torch.rand(1,2,4); beta=torch.rand(1,2,4)
    want,_=delta_scan(q,k,v,g,beta)
    backend=TestBackend()
    actual=ExtendedBackend.delta_state(backend,0,q,k,v,g,beta)
    torch.testing.assert_close(actual,want,rtol=2e-5,atol=2e-6)
    assert backend.calls=={"delta-qk":20,"delta-kk":12,
        "delta-state-innovation":24,"delta-state-readout":24}
