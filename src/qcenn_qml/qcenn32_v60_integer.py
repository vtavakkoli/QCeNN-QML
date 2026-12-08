"""V6.0 measured reversible integer primitives and explicit readout reuse.

A table entry is produced by a measured X/CX/CCX circuit, never by native
integer multiplication. Reusing the table and accumulating decoded digits
is CLASSICAL computation, not a fresh quantum MAC per model coordinate.
The direct accumulator benchmark separately executes actual multi-product
circuits with no intermediate measurements. All runs are ideal simulations.
"""
from functools import lru_cache
import math
from time import perf_counter
import numpy as np
from .reversible_integer import compile_signed_mac, circuit


@lru_cache(maxsize=8)
def program(bits, width):
    p=compile_signed_mac(bits,width)
    if p.wires>32:
        raise ValueError("Integer MAC exceeds 32 qubits")
    return p


def limit(bits):
    if bits not in (4,5):
        raise ValueError("Integer digit width must be 4 or 5")
    return (1<<(bits-1))-1


def encode_rows(x,bits):
    """Two balanced radix limbs, independent per-row scale, round to nearest."""
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Invalid fixed-point operands")
    m=limit(bits); radix=2*m+1; qmax=m*(1+radix)
    scale=np.max(np.abs(x),axis=-1)/qmax
    q=np.rint(x/np.where(scale[:,None]>0,scale[:,None],1)).astype(np.int64)
    q=np.clip(q,-qmax,qmax)
    low=(q+m)%radix-m
    high=(q-low)//radix
    if np.any(np.abs(high)>m):
        raise RuntimeError("Fixed-point digit overflow")
    digits=np.stack((low,high)).astype(np.int16)
    return digits,scale,radix


@lru_cache(maxsize=8)
def mac_instruction(bits,width):
    return circuit(program(bits,width)).to_instruction()


def accumulator_circuit(a,b,bits,width):
    """Exact signed accumulation of known basis inputs in one circuit."""
    from qiskit import QuantumCircuit
    a,b=list(map(int,a)),list(map(int,b))
    p=program(bits,width); m=limit(bits)
    if (not a or len(a)!=len(b) or any(abs(v)>m for v in a+b)
            or len(a)*m*m>(1<<(width-1))-1):
        raise ValueError("Accumulator overflow bound or invalid digits")
    qc=QuantumCircuit(p.wires,p.wires)
    body=mac_instruction(bits,width)
    mask=(1<<bits)-1
    for left,right in zip(a,b,strict=True):
        word=(left&mask)|((right&mask)<<bits)
        loaded=[k for k in range(2*bits) if (word>>k)&1]
        for k in loaded: qc.x(k)
        qc.append(body,range(p.wires))
        # MAC restores operands; unload them before loading next pair.
        for k in loaded: qc.x(k)
    qc.measure(range(p.wires),range(p.wires))
    return qc


def decode_accumulator(counts,bits,width,shots):
    p=program(bits,width)
    if len(counts)!=1 or sum(counts.values())!=shots:
        raise RuntimeError("Nondeterministic reversible integer readout")
    key=next(iter(counts))
    if len(key)!=p.wires or set(key)-{"0","1"}:
        raise RuntimeError("Invalid integer readout")
    state=int(key,2)
    if state&((1<<(2*bits))-1) or state>>p.work_offset:
        raise RuntimeError("Dirty input or ancilla register")
    word=(state>>p.output_offset)&((1<<width)-1)
    return word-(1<<width) if word>>(width-1) else word


class IntegerSimulator:
    """Bounded batch simulator. No dense statevector at 26–32 qubits."""
    def __init__(self,shots=4,seed=60,threads=1,batch=64):
        from qiskit_aer import AerSimulator
        if min(shots,threads,batch)<1:
            raise ValueError("Invalid simulator budget")
        self.shots=shots; self.seed=seed; self.batch=batch
        self.sim=AerSimulator(method="matrix_product_state",device="CPU",
            max_parallel_threads=threads,max_parallel_experiments=threads,
            max_parallel_shots=1)
        self.stats=dict(circuits=0,shots=0,max_qubits=0,max_depth=0,
                        cx_total=0,ccx_total=0,seconds=0.0)
        self.audit=[]

    def execute(self,jobs,bits,width):
        from qiskit import transpile
        out=[]
        for start in range(0,len(jobs),self.batch):
            batch=jobs[start:start+self.batch]; tick=perf_counter()
            qs=[accumulator_circuit(a,b,bits,width) for a,b in batch]
            seed=int(np.random.SeedSequence([self.seed,self.stats["circuits"]]).generate_state(1)[0])&0x7fffffff
            native=transpile(qs,basis_gates=["x","cx","ccx"],optimization_level=0,
                             seed_transpiler=seed,num_processes=1)
            r=self.sim.run(native,shots=self.shots,seed_simulator=seed).result()
            if not r.success: raise RuntimeError(str(r.status))
            for idx,(q,(a,b)) in enumerate(zip(native,batch,strict=True)):
                counts=r.get_counts(idx)
                value=decode_accumulator(counts,bits,width,self.shots)
                gates=q.count_ops()
                self.stats["circuits"]+=1; self.stats["shots"]+=self.shots
                self.stats["max_qubits"]=max(self.stats["max_qubits"],q.num_qubits)
                self.stats["max_depth"]=max(self.stats["max_depth"],q.depth())
                self.stats["cx_total"]+=int(gates.get("cx",0))
                self.stats["ccx_total"]+=int(gates.get("ccx",0))
                self.audit.append(dict(bits=bits,width=width,a=list(map(int,a)),
                    b=list(map(int,b)),counts=counts,value=value,seed=seed,
                    qubits=q.num_qubits,depth=q.depth()))
                out.append(value)
            self.stats["seconds"]+=perf_counter()-tick
            print("INTEGER_MEASURED",self.stats["circuits"],"shots",self.stats["shots"],flush=True)
        return out

    def table(self,bits):
        m=limit(bits); digits=range(-m,m+1)
        jobs=[([a],[b]) for a in digits for b in digits]
        values=self.execute(jobs,bits,2*bits)
        return np.asarray(values,dtype=np.int16).reshape(2*m+1,2*m+1)


def table_cost(bits):
    return sum((2*limit(b)+1)**2 for b in ([4,5] if bits=="adaptive" else [int(bits)]))


class IntegerEngine:
    """Measured digit table + classical vectorized radix accumulation.

    For matrix multiplication, each block uses per-vector scales. All
    digit products come from the measured table, including zero entries.
    No BLAS/native dot is used to produce the returned result.
    """
    def __init__(self,policy,tables,block=128,tolerance=.005,chunk=128):
        if policy not in ("4","5","adaptive") or min(block,chunk)<1 or not 0<tolerance<=1:
            raise ValueError("Invalid integer policy")
        self.policy=policy; self.tables=tables; self.block=block
        self.tolerance=tolerance; self.chunk=chunk
        self.stats={}
        for bits in ([4,5] if policy=="adaptive" else [int(policy)]):
            m=limit(bits)
            if np.asarray(tables[bits]).shape!=(2*m+1,2*m+1):
                raise ValueError("Invalid measured digit table")

    def encoded(self,a,b):
        bits=4 if self.policy=="adaptive" else int(self.policy)
        da,sa,radix=encode_rows(a,bits); db,sb,_=encode_rows(b,bits)
        if self.policy=="adaptive":
            def err(x,d,s):
                z=(d[0].astype(np.float64)+radix*d[1])*s[:,None]
                return float(np.max(np.linalg.norm(z-x,axis=-1)/
                                     np.maximum(np.linalg.norm(x,axis=-1),1e-30)))
            # Decide using independent operand errors, never dot/teacher error.
            if max(err(a,da,sa),err(b,db,sb))>self.tolerance:
                bits=5
                da,sa,radix=encode_rows(a,bits); db,sb,_=encode_rows(b,bits)
        return bits,da,db,sa,sb,radix

    def contract(self,a,b,key,paired=False):
        a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
        if (a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not a.shape[1]
                or (paired and len(a)!=len(b))):
            raise ValueError("Invalid integer contraction shapes")
        shape=(len(a),) if paired else (len(a),len(b))
        out=np.zeros(shape,np.float64)
        rec=self.stats.setdefault(key,dict(outputs=0,digit_lookups=0,
            lookups_by_bits={"4":0,"5":0},blocks_by_bits={"4":0,"5":0}))
        rec["outputs"]+=int(out.size)
        for off in range(0,a.shape[1],self.block):
            x=a[:,off:off+self.block]; y=b[:,off:off+self.block]
            bits,da,db,sa,sb,radix=self.encoded(x,y)
            tab=self.tables[bits]; m=limit(bits)
            rec["blocks_by_bits"][str(bits)]+=1
            count=int(out.size*x.shape[1]*4)
            rec["digit_lookups"]+=count; rec["lookups_by_bits"][str(bits)]+=count
            if paired:
                for start in range(0,len(x),self.chunk):
                    sl=slice(start,start+self.chunk)
                    acc=np.zeros(len(x[sl]),np.int64)
                    for i in range(2):
                        for j in range(2):
                            acc+=tab[da[i,sl]+m,db[j,sl]+m].sum(-1,dtype=np.int64)*radix**(i+j)
                    out[sl]+=acc*sa[sl]*sb[sl]
            else:
                for start in range(0,len(y),self.chunk):
                    sl=slice(start,start+self.chunk)
                    acc=np.zeros((len(x),len(y[sl])),np.int64)
                    for i in range(2):
                        for j in range(2):
                            acc+=tab[da[i,:,None,:]+m,db[j,None,sl,:]+m].sum(-1,dtype=np.int64)*radix**(i+j)
                    out[:,sl]+=acc*sa[:,None]*sb[None,sl]
        return out


def direct_matrix(a,b,bits,sim):
    """Actual accumulator circuits for every dot, block and limb pair."""
    m=limit(bits); width=11 if bits==4 else 10
    size=((1<<(width-1))-1)//(m*m)
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    da,sa,radix=encode_rows(a,bits); db,sb,_=encode_rows(b,bits)
    if a.shape[1]!=b.shape[1]: raise ValueError("Dot width mismatch")
    out=np.zeros((len(a),len(b)),np.int64)
    jobs=[]; tags=[]
    for row in range(len(a)):
        for col in range(len(b)):
            for i in range(2):
                for j in range(2):
                    for off in range(0,a.shape[1],size):
                        jobs.append((da[i,row,off:off+size],db[j,col,off:off+size]))
                        tags.append((row,col,i+j))
    for (row,col,power),value in zip(tags,sim.execute(jobs,bits,width),strict=True):
        out[row,col]+=value*radix**power
    return out*sa[:,None]*sb[None,:]
