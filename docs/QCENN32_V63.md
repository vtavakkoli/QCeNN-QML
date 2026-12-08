# V6.3 — coherent inference, terminal readout only

V6.3 now defaults to a separate coherent research track. V6.2.1 remains
the working full-width emulation baseline; V6.2.2 is unchanged. The prior
V6.3 NLL sweep is retained only as an explicit legacy path (see
[legacy documentation](QCENN32_V63_LEGACY_NLL.md)).

## Strict model-core contract

No intermediate measurement, reset, host activation readout/re-encoding,
measured digit-table lookup, native decoder fallback, or host next-token
feedback between generated tokens. Static parameter compilation and initial
embedding/input encoding remain classical, as does decoding the final
measured token sequence. Training is not quantum. A classical numerical
reference and basis interpreter are diagnostics, not substitutes for Aer.

The existing V4 scale-aware reversible compiler supports a 2-token prefix,
2–4 selected layers, 2–4 hidden coordinates, one head, restricted vocabulary,
and 2–3 generated tokens inside one circuit. V6.3 uses the verified
V6.2.1 selected checkpoint by default (V6.2.2 is optional), statically
extracts a slice, calibrates on disjoint token pairs, and uses the V4 fixed
point graph. It includes a reversible final norm, LM head, argmax and
in-circuit generated-token embedding. It does NOT preserve all parameters
or exactly reproduce the V6.2.1 arithmetic. It is not a full quantum LLM.

## Full scope

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" experiments/run_qcenn32_v63.py --scope full \
      --parent results/qcenn32-v621-full \
      --max-qubits 32 --output-dir results/qcenn32-v63-full-plan

This validates the parent hash and emits BLOCKED_FULL_COHERENT_COMPILER
(exit 2). Direct basis memory at 3 bits is 14,155,776 qubits for the
18 DeltaNet states alone, before workspace, KV, activations or error
correction. This is a representation-specific inventory, not a universal
lower bound. No complete 32-qubit coherent 0.8B compiler is implemented.

## Executable slice

    "$PY" experiments/run_qcenn32_v63.py --scope slice --engine plan \
      --parent results/qcenn32-v621-full --max-qubits 32 \
      --output-dir results/qcenn32-v63-slice-plan32

The default 32-qubit cap is strict; a resource failure is reported rather
than silently switching modes. To investigate a wider simulator-only
slice, explicitly change the budget based on the reported plan, use a
fresh directory, and choose --engine basis or --engine aer. The latter
actually executes the complete slice circuit per test input and obtains
the generated token IDs only from terminal counts. Optional --phase-witness
executes a separate interference test when outputs differ; constant outputs
cannot establish that witness. Gate audit rejects measurements before the
end, reset, classically conditioned operations and unrecognized instructions.
The slice is not evidence of full-model text quality or quantum advantage.

The 32-qubit full-model goal requires a new compressed coherent
representation, scalable reversible operator synthesis, lifetime scheduling,
full vocabulary and token-memory integration, and quality evaluation.
Do not declare success until all these are implemented and measured.
