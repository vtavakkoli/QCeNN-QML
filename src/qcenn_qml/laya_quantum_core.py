"""Trainable RY/CX decision circuit with a fixed classical input embedding."""
import numpy as np
import torch
from torch import nn



class QuantumCore(nn.Module):
    def __init__(self, width, labels):
        super().__init__()
        if not (24 <= width <= 32 and 2 <= labels <= 77):
            raise ValueError("Expected 24–32 wires and 2–16 or 77 labels")
        self.width, self.labels = width, labels
        self.bits = (labels - 1).bit_length()
        self.cells = np.array_split(np.arange(width - self.bits), self.bits)
        self.encoder_offset = nn.Parameter(.25 + .03*torch.randn(width - self.bits))
        self.output_angles = nn.Parameter(torch.zeros((1 << self.bits)-1))

    def inputs(self, embedding):
        # The embedding supplies fixed data angles. Learned RY angles are
        # applied on the same wires and can be fused by the simulator.
        return embedding + self.encoder_offset

    def branches(self, level):
        size = 1 << (self.bits-level)
        start = np.arange(1 << level)*size
        lo = np.clip(self.labels-start, 0, size//2)
        hi = np.clip(self.labels-start-size//2, 0, size//2)
        return hi > 0, hi/np.maximum(lo+hi, 1)

    def forward(self, embedding, classical=False):
        memory = self.inputs(embedding)
        p = embedding.new_ones((len(embedding), 1))
        for level, cell in enumerate(self.cells):
            n = 1 << level
            free, prior = self.branches(level)
            base = embedding.new_tensor(2*np.arcsin(np.sqrt(prior)))
            theta = base + self.output_angles[n-1:2*n-1]
            parity = memory[:, cell].cos().prod(dim=1, keepdim=True)
            if classical:
                logit = embedding.new_tensor(np.log(np.clip(prior, 1e-6, 1)/np.clip(1-prior, 1e-6, 1)))
                right = (logit + self.output_angles[n-1:2*n-1] + memory[:, cell].tanh().mean(1, keepdim=True)).sigmoid()
            else:
                right = (1-parity*theta.cos())/2
            right = right * embedding.new_tensor(free)
            p = torch.stack((p*(1-right), p*right), dim=-1).reshape(len(p), -1)
        return p[:, :self.labels]

    @torch.no_grad()
    def circuit(self, embedding):
        from qiskit import QuantumCircuit
        from .laya_encoding import ucry

        memory = self.inputs(embedding).cpu().numpy()
        angles = self.output_angles.cpu().numpy()
        qc = QuantumCircuit(self.width, self.bits)
        outputs = []
        offset = 0
        for level, cell in enumerate(self.cells):
            wires = list(range(offset, offset+len(cell)))
            out = wires[-1]+1
            for wire, theta in zip(wires, memory[cell], strict=True):
                qc.ry(float(theta), wire)
            for a, b in zip(wires, wires[1:]):
                qc.cx(a, b)
            n = 1 << level
            free, prior = self.branches(level)
            theta = (2*np.arcsin(np.sqrt(prior))+angles[n-1:2*n-1])*free
            ucry(qc, theta, outputs[::-1], out)
            ucry(qc, np.r_[np.zeros(n), np.pi*free], outputs[::-1]+[wires[-1]], out)
            outputs.append(out)
            offset = out+1
        qc.measure(outputs, list(reversed(range(self.bits))))
        return qc
