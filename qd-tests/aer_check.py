"""Bounded-bond whole-circuit simulation checked against every output code."""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from qiskit_aer import AerSimulator
import run_qcenn_v890_quantum as w
from qcenn_qml.quantum_diffusion_v870 import QuantumDiffusion87
def mps_output(qc,sim):
    # Contract from both ends. The central environment carries at most 256
    # output prefixes/suffixes per side instead of 4096 dense matrices.
    from qcenn_qml.quantum_diffusion_v890 import REGISTERS
    qc.save_matrix_product_state()
    res=sim.run(qc,shots=1).result()
    if not res.success: raise RuntimeError(res.status)
    gamma,bonds=res.data(0)["matrix_product_state"]
    def half(indices,left):
        rho=np.ones((1,1,1),dtype=np.complex128)
        for i in indices:
            a=np.stack(gamma[i])
            if i<len(bonds): a=a*np.asarray(bonds[i])
            if not left: a=a.transpose(0,2,1)
            pair=a.conj().transpose(0,2,1)@rho[:,None]@a
            if i in REGISTERS['output']:
                if not left: pair=pair.transpose(1,0,2,3)
                rho=pair.reshape(-1,a.shape[-1],a.shape[-1])
            else: rho=pair.sum(1)
        return rho.reshape(256,-1)
    left=half(range(16),True)
    right=half(range(31,15,-1),False)
    return (left@right.T).real.ravel()

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("--bond",type=int,default=128)
    parser.add_argument("--threads",type=int,default=2)
    a=parser.parse_args()
    m,tok,r=w.restore(a.run,'cpu')
    m=m.double().bind()
    prompt="Explain quantum computing in simple words."
    x,p=w.fixed_inputs(w.prompt_ids(tok,prompt),[w.MASK]*m.block,[0],m.context)
    start=time.monotonic()
    qc=QuantumDiffusion87.compile(m.circuit(x,p,False))
    opt=dict(method="matrix_product_state",max_parallel_threads=a.threads,
             matrix_product_state_truncation_threshold=1e-14,
             matrix_product_state_max_bond_dimension=a.bond,
             mps_sample_measure_algorithm="mps_apply_measure")
    sim=AerSimulator(**opt)
    # Copy before adding save_matrix_product_state.
    measured=qc.copy()
    measured.add_register(__import__('qiskit').ClassicalRegister(16))
    from qcenn_qml.quantum_diffusion_v890 import REGISTERS
    measured.measure(REGISTERS['output'],list(reversed(range(16))))
    observed=mps_output(qc,sim)
    ref=np.pad(m.full(m.encode(x,p)).numpy(),(0,16384))
    joint=dict(tv=float(abs(observed-ref).sum()/2),invalid=float(abs(observed[m.vocab:]).sum()),
               normalization=float(abs(observed.sum()-1)))
    print('MPS',joint,time.monotonic()-start,flush=True)
    w.write(a.run/'aer-joint.json',dict(sha=r['checkpoint_sha256'],options=opt,full=joint))
    if not np.isfinite(list(joint.values())).all() or max(joint.values())>=1.e-6: raise RuntimeError("bond too small or numerical error")
    counts=sim.run(measured,shots=512,seed_simulator=12345).result().get_counts().int_outcomes()
    if sum(counts.values())!=512 or max(counts)>=m.vocab: raise RuntimeError("invalid code")
    emp=np.zeros_like(ref)
    for k,v in counts.items(): emp[k]=v/512
    marginal=[]
    for j in range(4):
        axes=tuple(i for i in range(4) if i!=j)
        marginal.append(float(abs((emp-ref).reshape([16]*4).sum(axis=axes)).sum()/2))
    report=dict(options=opt,seed=12345,sha=r['checkpoint_sha256'],prompt=prompt,shots=512,
                marginal_tv=marginal,full=joint,seconds=time.monotonic()-start,raw=counts)
    print(marginal,report['seconds'],flush=True)
    if max(marginal)>2*np.sqrt(16/512): raise RuntimeError("marginal discrepancy")
    w.write(a.run/'aer-check.json',report)

if __name__=='__main__': main()
