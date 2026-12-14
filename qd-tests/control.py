"""V8.9 probability-only control, using identical recurrent angle tensors.
Dephase the two memory wires after each product of single-wire rotations.
The following CX is a permutation of the resulting probabilities.
This proxy must NEVER use a coherent circuit exporter.
"""
import torch
import run_qcenn_v890_quantum as runner
from qcenn_qml.quantum_diffusion_v890 import QuantumFirst89


class StochasticMemory(QuantumFirst89):
    def rotate(self, s, theta):
        # s contains square roots of population probabilities so that the
        # shared encode() routine can square the final amplitudes as usual.
        prob = s.square()
        flip = (theta / 2).sin().square()
        for bit, swaps in enumerate(([1, 0, 3, 2], [2, 3, 0, 1])):
            f = flip[..., bit:bit + 1]
            prob = prob * (1 - f) + prob[..., swaps] * f
        return torch.sqrt(prob.clamp_min(torch.finfo(prob.dtype).tiny))

    def circuit(self, *args, **kwargs):
        raise RuntimeError("The dephased control has no coherent exporter")


def architecture(version):
    if version != runner.VERSION:
        raise ValueError("Unexpected control version")
    return StochasticMemory


if __name__ == "__main__":
    import sys
    if sys.argv[1] not in ("train", "heldout", "fast50", "generate") or "aer" in sys.argv:
        raise SystemExit("Only tensor evaluation and training supported")
    runner.architecture = architecture
    runner.VERSION = "v890-paper-dephased"
    # The source data cache is shared, but trained weights must carry the
    # control version. Check the original version only while loading data.
    old_load = runner.cache_load

    def cache_load(*args, **kwargs):
        version = runner.VERSION
        try:
            runner.VERSION = "qcenn-v8.9.0-quantum-first"
            return old_load(*args, **kwargs)
        finally:
            runner.VERSION = version

    runner.cache_load = cache_load
    original_teacher = runner.load_teacher
    def load_teacher(*args):
        marker = runner.VERSION
        try:
            runner.VERSION = "qcenn-v8.9.0-quantum-first"
            return original_teacher(*args)
        finally:
            runner.VERSION = marker
    runner.load_teacher = load_teacher
    runner.main()
