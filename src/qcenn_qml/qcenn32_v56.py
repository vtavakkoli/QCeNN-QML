"""V5.6: targeted measured precision and stratified normalization.

All selected arithmetic still uses sampled V5.4 circuits. Host work includes
block partitioning, length-weighted readout sums and range encoding. No
classical reference is used to correct a measured result.
"""
import json
import math
import numpy as np
import torch
import torch.nn.functional as F

from .qcenn32_v54 import ParallelMeasured
from .qcenn32_v55 import (
    PrecisionMeasured as V55Measured, V55Backend, shots_for as v55_shots_for,
    capture_layers, hidden_errors,
)

VERSION = "qcenn32-v5.6-targeted-precision"


def positive_map(raw):
    """Parse explicit operator policies; reject booleans and duplicate keys."""
    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise ValueError("Duplicate operator: " + k)
            out[k] = v
        return out
    value = json.loads(raw, object_pairs_hook=pairs)
    if not isinstance(value, dict) or any(
        not isinstance(k, str) or not k or ":" in k or
        type(v) is not int or v < 1 for k, v in value.items()
    ):
        raise ValueError("Expected JSON object of operator names to positive integers")
    return value


def shots_for(kind, args):
    if kind in args.operator_shots:
        return args.operator_shots[kind]
    if kind.endswith("-moment") and args.moment_shots:
        return args.moment_shots
    return v55_shots_for(kind, args)


def block_for(kind, args):
    return args.operator_blocks.get(kind, args.dense_block)


def blocks(width, size):
    if width < 1 or size < 0:
        raise ValueError("Invalid width or block size")
    return math.ceil(width / (size or width))


class PrecisionMeasured(V55Measured):
    def _parallel(self, layer, kind, op, jobs):
        original = self.args.shots
        self.args.shots = shots_for(kind, self.args)
        try:
            return ParallelMeasured._parallel(self, layer, kind, op, jobs)
        finally:
            self.args.shots = original

    def full_linear(self, layer, kind, x, weight, bias, call):
        # The inherited implementation uses a float64 sum of sampled block
        # readouts before casting back to the model dtype.
        original = self.args.dense_block
        self.args.dense_block = block_for(kind, self.args)
        try:
            return super().full_linear(layer, kind, x, weight, bias, call)
        finally:
            self.args.dense_block = original

    def moments(self, layer, kind, x, call):
        width = x.shape[-1]
        size = self.args.moment_block or width
        if size >= width:
            return super().moments(layer, kind, x, call)
        rows = x.detach().to(device="cpu", dtype=torch.float32).reshape(-1, width).numpy()
        jobs = [((call, i, start), row[start:start+size])
                for i, row in enumerate(rows)
                for start in range(0, width, size)]
        result = self._parallel(layer, kind, "moment", jobs)
        if len(result) != len(jobs):
            raise RuntimeError("Missing stratified moment readout")
        means = np.zeros(len(rows), dtype=np.float64)
        for job, rec in zip(jobs, result, strict=True):
            i = job[0][1]
            value = float(rec["value"])
            if not math.isfinite(value) or value < 0:
                raise RuntimeError("Invalid measured second moment")
            means[i] += len(job[1]) * value / width
        if any(np.any(row) and m <= 0 for row, m in zip(rows, means, strict=True)):
            raise RuntimeError("Nonzero row with zero measured mass; raise shots")
        return torch.from_numpy(means.astype(np.float32)).reshape(
            *x.shape[:-1], 1).to(x.device, non_blocking=False)


class V56Backend(V55Backend):
    def linear(self, i, kind, x, weight, bias=None):
        if self.mode != "full":
            raise ValueError("V5.6 supports full-arithmetic prefix scopes only")
        family = ("projection" if kind.startswith("projection-") else
                  "adapter" if kind.startswith("adapter-") else
                  "head" if kind == "lm-head" else "mlp")
        width = x.shape[-1] + int(bias is not None)
        n = (x.numel() // x.shape[-1]) * len(weight) * blocks(
            width, block_for(kind, self.precision))
        if self.route(i, family, kind, n):
            return self.measured.full_linear(i, kind, x, weight, bias, self.call_id)
        return F.linear(x, weight, bias)

    def moments(self, i, family, kind, x):
        x = x.float()
        width = x.shape[-1]
        n = (x.numel() // width) * blocks(width, self.precision.moment_block)
        if self.route(i, family, kind, n):
            y = self.measured.moments(i, kind, x, self.call_id)
            self.measured.compare(i, kind, y, x.square().mean(-1, keepdim=True))
            return y
        return x.square().mean(-1, keepdim=True)


def validate_prior(prior, args):
    """Require a compatible, measured, lower-prefix pass before expansion."""
    if prior.get("version") != VERSION or prior.get("status") not in (
        "DIAGNOSTIC_PASS", "SIMULATION_PASS"
    ):
        raise ValueError("Prerequisite is not a successful V5.6 report")
    if prior.get("quality_gate_passed") is not True or prior.get("prefix_hidden_gate_passed") is not True:
        raise ValueError("Prerequisite quality/hidden gate failed")
    cfg = prior.get("configuration", {})
    previous = {2: 1, 4: 2, 8: 4, 12: 8, 16: 12, 24: 16}
    old_prefix = cfg.get("prefix_layers")
    if args.prefix_layers == 24 and not args.token_ids:
        if old_prefix != 24 or prior.get("generalization_sample_size_gate") is not False:
            raise ValueError("Full held-out evaluation requires a passed full-model diagnostic")
    elif old_prefix != previous.get(args.prefix_layers):
        raise ValueError("Prerequisite must be the preceding validated prefix")
    keys = ("checkpoint", "expected_v3_sha", "expected_candidate_sha",
            "product_scale", "dense_block", "operator_blocks", "operator_shots",
            "moment_block", "moment_shots", "shots", "dense_shots", "critical_shots",
            "min_top1", "max_logit_rmse", "max_nll_increase", "max_qubits")
    for k in keys:
        if cfg.get(k) != getattr(args, k):
            raise ValueError("Prerequisite policy mismatch: " + k)
    if args.token_ids and cfg.get("token_ids") != args.token_ids:
        raise ValueError("Prerequisite diagnostic token IDs differ")


def quality_failures(output_failures, prefix_rmse, threshold):
    result = list(output_failures)
    if not math.isfinite(prefix_rmse) or prefix_rmse > threshold:
        result.append("prefix hidden-state RMSE")
    return result
