import itertools
import pytest
from qcenn_qml.qwen35_qcoherent import (
    Format,Graph,compile_graph,decoder_graph,demo_spec,pack_input,run_basis,
    resources,circuit,full_register_estimate,
)


def test_all_scalar_codes_and_signed_argmax():
    f=Format(); g=Graph(f,2)
    a,b=0,1
    outs=[g.add(a,b),g.sub(a,b),g.mul(a,b),g.norm([a,b])[0],g.argmax([a,b])]
    p=compile_graph(g,outs)
    for i,j in itertools.product(range(8),repeat=2):
        values=[f.decode(i),f.decode(j)]
        ref=g.reference(values,outs)
        actual,clean=run_basis(p,pack_input(f,values))
        assert clean
        assert actual==sum(x<<(f.bits*k) for k,x in enumerate(ref))
        assert ref[-1]==int(f.signed(j)>f.signed(i))
    assert len(p.gates)==resources(g,outs)["logical_gates"]


def test_complete_hybrid_decoder_end_to_end():
    f=Format()
    g,outs=decoder_graph(demo_spec(),f)
    p=compile_graph(g,outs)
    for xs in ([1.,-.5,.5,1.],[-1.,.5,0.,-.5],[0.,0.,0.,0.],[1.5,-2.,-2.,1.5]):
        actual,clean=run_basis(p,pack_input(f,xs))
        ref=g.reference(xs,outs)
        assert clean and actual==sum(x<<(f.bits*k) for k,x in enumerate(ref))
        assert ref[0]==max(range(len(ref)-1),key=lambda j:f.signed(ref[j+1]))
    assert set(p.counts)<={"x","cx","ccx"}
    assert resources(g,outs)["intermediate_measurements"]==0


def test_resource_limits():
    g,outs=decoder_graph(demo_spec(),Format())
    with pytest.raises(RuntimeError,match="budget"): compile_graph(g,outs,max_gates=10)
    with pytest.raises(RuntimeError,match="budget"): compile_graph(g,outs,max_qubits=10)
    assert full_register_estimate()["basis_memory_qubits_if_all_resident"]==37748736


def test_actual_quantum_superposition_and_phase_witness_small_primitive():
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import Statevector
    f=Format()
    g=Graph(f,1)
    # Identity graph isolates the coherent interface and output copy.
    p=compile_graph(g,[0])
    x,y=pack_input(f,[0.]),pack_input(f,[.5])
    q=circuit(p,x,second=y)
    assert all(i.operation.name not in ("measure","reset") for i in q.data[:-4])
    v=Statevector.from_instruction(q.remove_final_measurements(inplace=False))
    assert sorted(abs(z)**2 for z in v.data if abs(z)>1e-10)==pytest.approx([.5,.5])
    witness=circuit(p,x,second=y,phase_probe=0)
    v=Statevector.from_instruction(witness.remove_final_measurements(inplace=False))
    assert v.probabilities([p.nqubits])[1]==pytest.approx(1.)


def test_structure_of_full_qiskit_circuit():
    pytest.importorskip("qiskit")
    g,outs=decoder_graph(demo_spec(),Format()); p=compile_graph(g,outs)
    q=circuit(p,0)
    assert q.num_qubits==p.nqubits
    assert q.count_ops().get("measure",0)==len(p.output_wires)
    assert not q.count_ops().get("reset",0)
    assert all(i.operation.name!="measure" for i in q.data[:-len(p.output_wires)])


def test_two_generated_tokens_remain_inside_same_program():
    f=Format()
    g,outs=decoder_graph(demo_spec(),f,generation_steps=2,token_only=True)
    p=compile_graph(g,outs)
    assert len(outs)==2
    assert any(n.kind=="token_embedding_lookup" for n in g.nodes)
    for x in ([1.,-.5,.5,1.],[-1.,.5,0.,-.5]):
        actual,clean=run_basis(p,pack_input(f,x))
        expect=g.reference(x,outs)
        assert clean and actual==expect[0]+(expect[1]<<f.bits)
    assert resources(g,outs)["state_reencodings"]==0


def test_independent_decoder_reference():
    from qcenn_qml.qwen35_qcoherent_reference import reference_decoder
    f=Format(); spec=demo_spec()
    for steps in (1,2,3):
        g,outs=decoder_graph(spec,f,generation_steps=steps)
        for x in ([1.,-.5,.5,1.],[-1.,.5,0.,-.5],[0.,0.,0.,0.]):
            r,stats=reference_decoder(spec,f,x,steps)
            assert r==g.reference(x,outs)
            assert stats["quantized_values"]>0
