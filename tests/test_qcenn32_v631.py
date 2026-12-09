import itertools
import pytest
from qcenn_qml.qwen35_qcoherent import Format, decoder_graph, demo_spec, run_basis, circuit
from qcenn_qml.qcoherent_scaled import ScaledGraph
from qcenn_qml.qcoherent_pebble import BitGraph, ZERO, ONE, specialize, schedule, choose_schedule, compile_schedule
from qcenn_qml.qcoherent_compile import compile_optimized
from run_qcenn32_v63_coherent import audit

def check(g,outs,program,packed):
    x=[g.decode_node(i,(packed>>(g.f.bits*i))&g.f.mask) for i in range(g.ninputs)]
    want=sum(v<<(g.f.bits*i) for i,v in enumerate(g.reference(x,outs)))
    actual,clean=run_basis(program,packed)
    assert clean and actual==want

def test_all_scalar_codes_and_constant_aliases():
    g=ScaledGraph(Format(3,1),2)
    a,b=0,1
    s=g.add(a,b)
    t=g.mul(s,b)
    u=g.sub(t,s)
    idx=g.argmax([s,t,u])
    outs=[u,idx,g.raw(0),g.raw(3),a]
    g.calibrate([[-2.,-1.],[1.,2.],[2.,-2.]])
    bits=specialize(g,outs)
    assert bits.stats["constant_bits"]>0
    for budget in (0,2,8,32):
        plan=schedule(bits,budget)
        p=compile_schedule(bits,plan,max_qubits=500,max_gates=2_000_000)
        assert len(p.gates)==plan[0]["logical_gates"]
        for packed in range(64):
            check(g,outs,p,packed)

def test_recomputation_and_exact_budget():
    g=ScaledGraph(Format(3,1),2)
    a,b=0,1
    c=g.mul(a,b)
    d=g.add(c,a)
    e=g.mul(d,b)
    f=g.sub(e,d)
    outs=[f]
    g.calibrate([[-2.,-1.],[1.,2.],[2.,-2.]])
    bits=specialize(g,outs)
    plan,trials=choose_schedule(bits,(0,2,8,32))
    assert plan is not None and len(trials)==4
    p=compile_schedule(bits,plan,max_qubits=500)
    for packed in range(64): check(g,outs,p,packed)
    with pytest.raises(RuntimeError,match="budget"):
        compile_schedule(bits,plan,max_qubits=1)
    assert choose_schedule(bits,(0,),max_gates=1)[0] is None

def test_identical_decoder_and_width_reduction():
    g,outs=decoder_graph(demo_spec(),Format(3,1),2,True,graph_factory=ScaledGraph)
    cal=[[.02,-.01,.03,.01],[-.03,.01,-.02,.04],[.03,.02,-.04,-.01],
         [.01,.03,-.01,.02]]
    g.calibrate(cal)
    old=compile_optimized(g,outs,segment_nodes=80)
    bits=specialize(g,outs)
    chosen,trials=choose_schedule(bits,(0,2,8,32))
    assert chosen is not None
    p=compile_schedule(bits,chosen,max_qubits=old.nqubits)
    assert p.nqubits<old.nqubits
    for packed in [g.packed(x) for x in cal]+[0,4095,1234,2048]:
        assert run_basis(p,packed)==run_basis(old,packed)
        check(g,outs,p,packed)

def test_phase_witness_small_actual_aer():
    from qiskit_aer import AerSimulator
    g=ScaledGraph(Format(3,1),1)
    out=g.scale(0,2.)
    g.calibrate([[.01],[.02]])
    bits=specialize(g,[out])
    p=compile_schedule(bits,schedule(bits,8),max_qubits=32)
    x,y=[g.packed([v]) for v in (0.,.02)]
    a,b=[run_basis(p,k)[0] for k in (x,y)]
    diff=a^b
    assert diff
    qc=circuit(p,x,second=y,phase_probe=(diff&-diff).bit_length()-1)
    assert audit(qc)["intermediate_measurements"]==0
    sim=AerSimulator(method="matrix_product_state",max_parallel_threads=1)
    assert sim.run(qc,shots=8,seed_simulator=42).result().get_counts()=={"1":8}
    echo=qc.copy()
    z=[i for i,ins in enumerate(echo.data) if ins.operation.name=="z"]
    assert len(z)==1
    del echo.data[z[0]]
    assert sim.run(echo,shots=8,seed_simulator=42).result().get_counts()=={"0":8}


def test_recomputed_controls_and_nontrivial_phase():
    # 2 = a XOR b; 3 = 2 XOR a; 4 = 3 AND b.
    # After 3, 2 can be cleared; erasing 3 later requires rebuilding 2.
    bits=BitGraph(2,{2:((0,),(1,)),3:((0,),(2,)),4:((1,3),)},(4,),{})
    scheduled=schedule(bits,1)
    assert scheduled[0]["recomputation_uncomputations"]>=1
    assert scheduled[0]["recomputed_bits"]>=1
    p=compile_schedule(bits,scheduled,max_qubits=32)
    for packed in range(4):
        assert run_basis(p,packed)==((packed>>1)&1,True)
    from qiskit_aer import AerSimulator
    q=circuit(p,0,second=2,phase_probe=0)
    assert audit(q)["intermediate_measurements"]==0
    sim=AerSimulator(method="matrix_product_state",max_parallel_threads=1)
    assert sim.run(q,shots=8,seed_simulator=42).result().get_counts()=={"1":8}


def test_constant_output_gate_budget():
    bits=BitGraph(1,{},(ONE,ONE,ZERO),{})
    plan,trials=choose_schedule(bits,(0,),max_gates=1)
    assert plan is None and trials[0]["status"]=="BLOCKED_GATE_BUDGET"
    plan=schedule(bits,0,max_gates=2)
    p=compile_schedule(bits,plan,max_qubits=4,max_gates=2)
    assert run_basis(p,0)==(3,True)
    assert run_basis(p,1)==(3,True)
