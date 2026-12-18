# Example inputs

## Make a prediction

- [Customer-service Router](../docs/getting-started/laya.md) runs against the local Typed Decisions bundle.
- [Text classification](../qcenn_laya_hf_update/examples/router_quickstart.py) uses the separate AG News and Banking77 checkpoints.
- [Typed Decisions request](../laya-v090/example.json) works with [predict.py](../laya-v090/predict.py).
- [V0.4 request](laya_v040_request.json) belongs to the [earlier workflow](../docs/QCENN_LAYA_V040.md).

## Reproduce a research protocol

The Python modules in this directory supply [definitions](v680_definitions.py), [probe inputs](v700_probe.py), [pairs](v800_pairs.py), [compositions](v820_composition.py) and [sentence fixtures](v860_sentence_data.py). Preserve the study splits when reusing them. See the [catalog](../docs/README.md) for the corresponding runners.
