"""Small independent checks; no pretrained model download needed."""
from types import SimpleNamespace
import numpy as np
import pytest
from qcenn_qml.qwen35_attention import streamed_index_circuit, stage_plan, decode_index_counts


@pytest.mark.parametrize("features", [1, 4, 7])
def test_streamed_score_probability(features):
    from qiskit.quantum_info import Statevector
    q = np.resize([1,-1,0,1], features)
    keys = np.stack([q, -q, np.zeros_like(q)])
    cap, temperature = .8, 1.2
    circuit = streamed_index_circuit(q, keys, cap=cap, temperature=temperature)
    state = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False))
    ib = circuit.metadata["index_bits"]
    flag = circuit.metadata["flag_qubit"]
    actual = state.probabilities(qargs=[*range(ib), flag])[2**ib:2**ib+len(keys)]
    expected = np.exp(np.minimum(keys@q/(np.sqrt(features)*temperature),cap)-cap)/len(keys)
    np.testing.assert_allclose(actual, expected, atol=1e-8)
    # Every workspace qubit must return to zero.
    for bit in range(ib, flag):
        assert state.probabilities(qargs=[bit])[1] < 1e-10


def test_decode_and_stage_plan():
    np.testing.assert_array_equal(decode_index_counts({"100": 3,"101": 2,"000": 5},3,2,10),[3,2,0])
    full = [3,7,11,15,19,23]
    plan = stage_plan(full, SimpleNamespace(layers=None,stage_counts="1,6",individual=False))
    assert plan == [("cumulative-1",[3]),("cumulative-6",full)]
    with pytest.raises(ValueError):
        stage_plan(full,SimpleNamespace(layers="0",stage_counts=None,individual=False))


def test_exact_mask_and_full_width():
    torch = pytest.importorskip("torch")
    from qcenn_qml.qwen35_attention import exact_weights, allowed_mask
    q = torch.ones(1,2,3,256)
    k = q.clone()
    k[:,:,1,-1] = -1
    mask = allowed_mask(q,k,None)
    w = exact_weights(q,k,mask,cap=20.,temperature=1.)
    assert w.shape == (1,2,3,3)
    assert w[0,0,0,0] == 1
    assert w[0,0,0,1] == 0
    assert w[0,0,2,1] < w[0,0,2,0]
    torch.testing.assert_close(w.sum(-1),torch.ones(1,2,3))
