"""Exact signed two's-complement reversible integer MAC primitives.

These are polynomial-size X/CX/CCX circuits with no measurement or reset.
They implement unscaled integer arithmetic, NOT the complete fixed-scale
V4.2 tensor graph. Scale conversion, saturation, nonlinear kernels and the
full-network scheduler still need gate lowering.
"""
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class IntegerMAC:
    bits: int
    accumulator_bits: int
    wires: int
    gates: tuple

    @property
    def output_offset(self): return 2*self.bits

    @property
    def work_offset(self): return self.output_offset+self.accumulator_bits

    def resources(self):
        return {"operand_bits":self.bits,"accumulator_bits":self.accumulator_bits,
                "logical_qubits":self.wires,"logical_gates":len(self.gates),
                "gate_counts":dict(Counter(g[0] for g in self.gates)),
                "intermediate_measurements":0,"intermediate_resets":0,
                "operation":"signed integer multiply accumulate modulo 2^accumulator_bits"}


def _ripple_add(a,b,carry):
    """Cuccaro majority/unmajority; b <- a+b mod 2^w, a/carry restored."""
    if len(a)!=len(b) or not a: raise ValueError("Adder width")
    result=[]
    for j,(x,y) in enumerate(zip(a,b,strict=True)):
        c=carry if j==0 else a[j-1]
        result.extend((("cx",x,y),("cx",x,c),("ccx",c,y,x)))
    for j in reversed(range(len(a))):
        x,y=a[j],b[j]; c=carry if j==0 else a[j-1]
        result.extend((("ccx",c,y,x),("cx",x,c),("cx",c,y)))
    return result


def _control(gates,ctrl,work):
    """One additional control, decomposed with a reusable clean ancilla."""
    out=[]
    for op,*w in gates:
        if ctrl in w or work in w: raise ValueError("Aliased controlled adder")
        if op=="cx":
            out.append(("ccx",ctrl,*w))
        elif op=="ccx":
            x,y,z=w
            out.extend((("ccx",ctrl,x,work),("ccx",work,y,z),("ccx",ctrl,x,work)))
        else: raise ValueError(op)
    return out


def compile_signed_mac(bits,accumulator_bits=None):
    """|a,b,c,0> -> |a,b,c+a*b mod 2^W,0>, for arbitrary basis/superposition.

    a and b are signed n-bit words. c is an arbitrary W-bit accumulator.
    W >= 2*n permits an exact signed product before optional accumulator
    overflow. Complexity O(nW) elementary logical gates.
    """
    if not isinstance(bits,int) or bits<2: raise ValueError("Operand width")
    n=bits; w=2*n if accumulator_bits is None else accumulator_bits
    if not isinstance(w,int) or w<2*n: raise ValueError("Accumulator must hold full signed product")
    a=list(range(n)); b=list(range(n,2*n))
    c=list(range(2*n,2*n+w)); temp=list(range(2*n+w,2*n+2*w))
    carry=2*n+2*w; extra=carry+1
    gates=[]
    addition=_ripple_add(temp,c,carry)
    for j,ctrl in enumerate(b):
        # Coherently copy the sign-extended a shifted by j into clean temp.
        copy=[("cx",a[min(k-j,n-1)],temp[k]) for k in range(j,w)]
        gates.extend(copy)
        ops=_control(addition,ctrl,extra)
        # The top bit in signed b has a negative coefficient.
        gates.extend(reversed(ops) if j==n-1 else ops)
        gates.extend(reversed(copy))
    if any(len(set(g[1:]))!=len(g)-1 for g in gates): raise RuntimeError("Aliased gate")
    return IntegerMAC(n,w,extra+1,tuple(gates))


def run_basis_mac(program,a,b,accumulator=0):
    """Classical exact basis-state gate interpreter; not quantum execution."""
    n=program.bits; w=program.accumulator_bits
    im=(1<<n)-1; om=(1<<w)-1
    initial=(a&im)|((b&im)<<n)|((accumulator&om)<<(2*n))
    state=initial
    for op,*q in program.gates:
        if op=="x" or (op=="cx" and (state>>q[0])&1) or (
            op=="ccx" and (state>>q[0])&1 and (state>>q[1])&1):
            state^=1<<q[-1]
    if state&((1<<(2*n))-1)!=initial&((1<<(2*n))-1):
        raise RuntimeError("Input register changed")
    clean=(state>>program.work_offset)==0
    return (state>>program.output_offset)&om,clean


def circuit(program):
    from qiskit import QuantumCircuit
    qc=QuantumCircuit(program.wires)
    for op,*wires in program.gates: getattr(qc,op)(*wires)
    return qc
