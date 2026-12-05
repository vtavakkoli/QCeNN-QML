import itertools
import math
import pytest
from qcenn_qml.qwen35_qcoherent import Format,decoder_graph,demo_spec,run_basis,circuit
from qcenn_qml.qcoherent_scaled import ScaledGraph
from qcenn_qml.qcoherent_compile import compile_optimized,plan_optimized,_terms
from qcenn_qml.qwen35_qcoherent_reference import reference_decoder


def test_boolean_mobius_all_codes():
    vals=[0,5,7,3,4,0,2,6]
    for code,y in enumerate(vals):
        value=0
        for mask,bits in _terms(vals,3):
            if code&mask==mask: value^=bits
        assert value==y


def test_small_embeddings_and_argmax_exact():
    f=Format(4,2); g=ScaledGraph(f,2)
    a,b=0,1
    outputs=[g.argmax([a,b]),g.add(a,b)]
    cal=[[-.012,.003],[.008,-.015],[.009,.013],[-.014,-.011]]
    g.calibrate(cal)
    p=compile_optimized(g,outputs,segment_nodes=3)
    for x in cal:
        expected=g.reference(x,outputs)
        got,clean=run_basis(p,g.packed(x))
        assert clean and got==expected[0]+(expected[1]<<f.bits)
        assert g.packed(x)!=0
        codes=[g.encode_node(i,v)[0] for i,v in enumerate(x)]
        assert expected[0]==int(f.signed(codes[1])>f.signed(codes[0]))
    assert len({g.packed(x) for x in cal})==len(cal)


def test_all_scalar_codes_compiler_and_workspace():
    f=Format(3,1); g=ScaledGraph(f,2)
    a,b=0,1
    c=g.add(a,b); d=g.mul(c,b); e=g.sub(d,c)
    outputs=[e,g.argmax([c,d,e])]
    g.calibrate([[-2.,-1.],[1.,2.],[2.,-2.]])
    for segment in (0,1,2,3):
        p=compile_optimized(g,outputs,segment_nodes=segment)
        assert len(p.gates)==plan_optimized(g,outputs,segment_nodes=segment)["logical_gates"]
        for i,j in itertools.product(range(8),repeat=2):
            x=[g.decode_node(0,i),g.decode_node(1,j)]
            ref=g.reference(x,outputs)
            value,clean=run_basis(p,i+(j<<f.bits))
            assert clean and value==ref[0]+(ref[1]<<f.bits)


def test_complete_scaled_decoder_and_segment_reduction():
    fmt=Format(3,1); spec=demo_spec()
    g,outs=decoder_graph(spec,fmt,2,False,graph_factory=ScaledGraph)
    cal=[[.02,-.01,.03,.01],[-.03,.01,-.02,.04],[.03,.02,-.04,-.01],
         [.01,.03,-.01,.02]]
    g.calibrate(cal)
    plan=plan_optimized(g,outs,segment_nodes=32)
    assert plan["logical_qubits"]<plan_optimized(g,outs,segment_nodes=0)["logical_qubits"]
    p=compile_optimized(g,outs,segment_nodes=32)
    for x in cal[:2]:
        floating=g.floating(x)
        ref,_=reference_decoder(spec,fmt,x,2,False,real=True)
        assert [floating[i] for i in outs]==pytest.approx(ref,abs=1e-8)
        out=g.reference(x,outs)
        got,clean=run_basis(p,g.packed(x))
        assert clean and got==sum(y<<(fmt.bits*i) for i,y in enumerate(out))
    assert plan["intermediate_measurements"]==0


def test_phase_witness_optimized_small():
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import Statevector
    fmt=Format(3,1); g=ScaledGraph(fmt,1); out=g.scale(0,2.)
    g.calibrate([[.01],[.02]])
    p=compile_optimized(g,[out],segment_nodes=1)
    x,y=[g.packed([v]) for v in (.0,.02)]
    a,b=[run_basis(p,k)[0] for k in (x,y)]
    diff=a^b
    assert diff
    q=circuit(p,x,second=y,phase_probe=(diff&-diff).bit_length()-1)
    v=Statevector.from_instruction(q.remove_final_measurements(inplace=False))
    assert v.probabilities([p.nqubits])[1]==pytest.approx(1.)


def test_calibration_freezes():
    g=ScaledGraph(Format(),1)
    g.calibrate([[.01],[.02]])
    with pytest.raises(RuntimeError,match="frozen"): g.calibrate([[1.],[2.]])
