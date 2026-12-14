import torch
import pytest
import run_qcenn_v890_quantum as w
from control import StochasticMemory
from fast import score_many

class Tokenizer:
    def encode(self,text,add_special_tokens=False):
        return list(text.encode('utf8'))

@pytest.mark.parametrize('arch,link',[(StochasticMemory,True),(w.QuantumFirst89,True),(w.QuantumFirst89,False)])
@torch.no_grad()
def test_batched_scoring_and_rank(arch,link):
    torch.manual_seed(187)
    m=arch(torch.randn(49152,4),block=3,context=5,chunk=4,linked=link).double().bind()
    tok=Tokenizer()
    req=[([1,2],s,b) for s in ('a','answer','multiblock') for b in (True,False)]
    assert score_many(m,tok,req,7)==pytest.approx([w.score(m,tok,h,s,4,b) for h,s,b in req],abs=1e-10)
    x,p=w.fixed_inputs([1,2],[w.MASK]*3,[0],m.context)
    prob=m.full(m.encode(x,p))
    assert abs(float(prob.sum())-1)<1e-12
    vals=torch.linalg.svdvals(prob.reshape(192,256))
    assert vals[32 if link else 2]<1e-10*vals[0]
    if arch==StochasticMemory:
        with pytest.raises(RuntimeError): m.circuit(x,p)

def test_classical_transition():
    m=StochasticMemory(torch.zeros(49152,3),context=4,block=3,chunk=4)
    state=torch.tensor([[1.,0.,0.,0.]])
    theta=torch.full((1,2),torch.pi/2)
    torch.testing.assert_close(m.rotate(state,theta).square(),torch.full_like(state,.25))
    torch.testing.assert_close(m.rotate(m.rotate(state,theta),theta).square(),torch.full_like(state,.25))
