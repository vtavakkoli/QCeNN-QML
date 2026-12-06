# V5.3: three next experiments

I: generalization — actual circuit samples from every recurrent output in all
288 heads on disjoint official test windows. No surrogate sampling. Full-vocab
next-token NLL, perplexity, teacher and candidate top-1, true target accuracy,
paired window bootstrap, multiple simulation seeds and optional saved logits.
Shards have independent processes; aggregate only identical configurations
and all disjoint window IDs. Repeated seeds are not additional text examples.

J: all six full-attention layers — measure every causal Q/K dot and fused
softmax/value circuit, inject all measured attention value components. Uses
existing 8-bit gap encoding and postselection, no classical weighted value sum.
Recurrent outputs remain classical in J; joint mode samples both attention and
recurrent outputs in the same forward pass.

K: full-model routed arithmetic — plan all 24 layers, all recurrent outputs,
all six attention layers, projections, MLPs, normalization, gates, RoPE,
adapters, residuals, full vocabulary output (no vocabulary subset), and
coordinate readout of host-selected input embedding rows. Use --plan-only
first, then --execute-full with explicit total shot and circuit budgets.
No exact fallback. A budget/quality failure is a result, not a pass.
Full mode is hybrid, not coherent end-to-end quantum execution: host selection
of embeddings, input/state preparation, dual coefficients, fixed tables,
quantization, masks, orchestration, readout remain classical. There is no
physical-QPU or quantum-advantage claim.

The batched simulator appends raw measurement records to JSONL and writes the
summary once per window. CPU Aer parallel experiments and configurable
transpiler workers use the allocated CPU threads; one model GPU per process.
Run independent shards on allocated GPUs. Full mode is deliberately expensive;
plan size is not a speed estimate and the simulator may fail at the requested
budget. Do not equate operator coverage with a fully quantum model.

Example generalization shard (4 shards, 16 windows of 8 tokens):
    
    "$PY" -u scripts/run_qcenn32_v53.py --experiment generalization \
      --v3-dir results/qcenn24-qmemory-v3 --candidate-dir results/qcenn32-v52-snapshot \
      --windows 16 --seq-len 8 --shards 4 --shard-index 0 --shots 4096 \
      --threads 32 --batch-circuits 256 --compile-workers 1 \
      --max-circuits 1200000 --max-total-shots 5000000000 --save-logits \
      --output-dir results/qcenn32-v53-I-seed0-shard0

Aggregate after all shards complete (repeat with a distinct --seed for
multi-seed validation, then aggregate both sets):

    "$PY" scripts/aggregate_qcenn32_v53.py results/qcenn32-v53-I-*/report.json \
      --output results/qcenn32-v53-I-aggregate.json

J can use --experiment attention --windows 16 --seq-len 8 --shots 65536.
K preflight: --experiment full --windows 1 --seq-len 2 --plan-only.
Set the measured K budgets from the report, not from assumptions. Full mode
uses one full-width overlap per linear output; dense pretrained rows make
circuit preparation costly. Circuit width stays within --max-qubits <=32,
but narrow width alone says nothing about total computational cost.
