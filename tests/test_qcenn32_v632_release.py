import numpy as np
import torch
from qcenn_qml.qcoherent_student import Config,Student
from release_qcenn32_v632 import first_marginals,label_codes,rank,summarize

def test_missing_letter_labels_and_digits():
    class Tokenizer:
        def encode(self,x,add_special_tokens=False):
            return [ord(x)]
    tok=Tokenizer(); mapping={ord("0"):1,ord("1"):2}
    assert label_codes(tok,["A","B"],mapping) is None
    assert label_codes(tok,["0","1"],mapping)==[1,2]
    assert label_codes(tok,["0","0"],mapping) is None

def test_frozen_marginals():
    m=Student(Config(2,2,2,1))
    p=first_marginals(m,"cpu",batch=4)
    np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
    np.testing.assert_allclose(p[1,2],m.joint_two(torch.tensor([1,2])).sum(-1).numpy(),atol=1e-6)

def test_ties_and_context_collapse():
    x=rank([.1,.1],1)
    assert x["prediction"] is None and x["tie_adjusted_credit"]==.5
    x["context_codes"]=[0,0]
    rows=[{"choices":2,"numeric":x},{"choices":2,"numeric":{**rank([.2,.1],0),"context_codes":[0,0]}}]
    s=summarize(rows,"numeric")
    assert s["constant_context"] and s["coverage"]==1 and s["accuracy_all"]==.5
    s=summarize([{"choices":2,"numeric":None}],"numeric")
    assert s["accuracy_all"] is None and s["coverage"]==0
