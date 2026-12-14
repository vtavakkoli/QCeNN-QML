"""Independently recover every output probability from the exported Qiskit gates.
Separate the hidden gates and output gates, preserving all computational controls.
Use Qiskit Statevector on 16 hidden qubits and at most 12 local qubits per digit.
No model factor tables, hand-coded CX permutations, or tree angles in the oracle.
"""
import argparse
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
import torch
import run_qcenn_v890_quantum as w


def recover(qc):
    hidden=QuantumCircuit(16)
    cells=[QuantumCircuit(8)]+[QuantumCircuit(12) for _ in range(3)]
    for i,c in enumerate(cells):
        c.h(range(4,c.num_qubits))
    for ins in qc.data:
        ids=[qc.find_bit(q).index for q in ins.qubits]
        if all(i%8<4 for i in ids):
            hidden.append(ins.operation,[4*(i//8)+i%8 for i in ids])
        else:
            g=max(ids)//8
            mapping={8*g+4+j:3-j for j in range(4)}
            mapping.update({8*g+j:4+j for j in range(4)})
            if g:
                mapping.update({8*g-4+j:11-j for j in range(4)})
            cells[g].append(ins.operation,[mapping[j] for j in ids])
    probs=Statevector.from_instruction(hidden).probabilities().reshape([16]*4).T
    # Conditional tables in (previous digit, local hidden, next digit) order.
    banks=[Statevector.from_instruction(c).probabilities().reshape(-1,16,16)*2**(c.num_qubits-4) for c in cells]
    for b in banks:
        np.testing.assert_allclose(b.sum(-1),1.,atol=1.e-10,rtol=0.)
    v=np.einsum('abcd,ai->ibcd',probs,banks[0][0])
    v=np.einsum('ibcd,ibj->ijcd',v,banks[1])
    v=np.einsum('ijcd,jck->ijkd',v,banks[2])
    return np.einsum('ijkd,kdl->ijkl',v,banks[3]).flatten()


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('runs',type=Path,nargs='+')
    parser.add_argument('--queries',type=int,default=3)
    a=parser.parse_args()
    _,data,_=w.cache_load(a.cache,True)
    d=data['test']
    ix=w.target_index(d)
    sample=ix[torch.linspace(0,len(ix)-1,a.queries).long()]
    x,p,y=w.corrupt(d,sample,'ar',torch.Generator())
    for path in a.runs:
        m,tok,r=w.restore(path,'cpu')
        if w.sha(a.cache/'cache.json')!=r['cache_sha256']: raise RuntimeError("incorrect cache")
        m=m.double().bind()
        results=[]
        for i in range(len(x)):
            q=x[i:i+1],p[i:i+1]
            qc=m.circuit(*q,False)
            out=recover(qc)
            ref=m.full(m.encode(*q)).numpy()
            v=np.pad(ref,(0,65536-len(ref)))
            row=dict(test_index=sample[i].tolist(),tv=.5*float(abs(out-v).sum()),
                     normalization=float(abs(out.sum()-1)),invalid=float(out[len(ref):].sum()))
            print(path,row,flush=True)
            if not all(0<=row[k]<1.e-9 for k in ('tv','normalization','invalid')): raise ValueError(row)
            results.append(row)
        w.write(path/'trace.json',dict(sha=r['checkpoint_sha256'],rows=results))
if __name__=='__main__': main()
