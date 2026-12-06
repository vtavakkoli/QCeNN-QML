# V4.3 full-width numerical precision experiment

The V4.2 full-width floating path matched 117/124 V3 predictions (94.35%,
2.98% relative logit RMSE), but scalar-per-tensor 16-bit static scales
failed (81/124 top-1, +0.47057 NLL). This is a preliminary result, not a
full quantum model. V4.3 keeps the exact V4.2 architecture, adds immutable
head/channel-resolved scales and mixed bit widths, and reports saturation
and rounded-to-zero per named register. It does not silently bypass fixed
precision for sensitive operators.

For matched exploratory comparison on the original seed, use the same
4 calibration/4 test windows, sequence length 32, and set --bits 24.
For the new experiment use --bits 16 --critical-bits 24
--scale-mode channel --headroom 2.0. All scales are trained only on
calibration windows, and attention/conv history axes are reduced rather
than bound to a specific context position. The full vocabulary logits
retain a common scale. Power-of-two scale rounding is optional and must
be tested independently; it simplifies later arithmetic synthesis but
may waste resolution. A tensor with all-zero calibration retains a floor;
this cannot guarantee coverage on unseen data.

Use a larger independent calibration/evaluation seed and matched test
set before a scientific claim. Do not select on repeated held-out tests
and then describe them as confirmatory. No new quantum circuit execution,
full-model gate lowering, or QPU validation is implemented in this change.
The resource inventory remains a uniform-width estimate, not the exact
mixed-width circuit requirement.
