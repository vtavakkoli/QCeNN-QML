from qcenn_laya import __version__
from qcenn_laya.laya_fast50 import features, predict
import numpy as np

def test_version_and_fast50():
    assert __version__ == "1.0.0"
    f = features({"question": "What is blue?", "choices": ["sky", "grass", "snow"]})
    p, circuit_data = predict(f, 24, np.zeros(513), True)
    np.testing.assert_allclose(p.sum(), 1)
    assert np.all(p >= 0)
    assert circuit_data[2].width == 24
