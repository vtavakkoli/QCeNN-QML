# QCeNN-24 measured-overlap experiment (reference V1)

A new, explicitly hybrid circuit backend for the exact trained 4-bit adapter
checkpoint 5be475f4739af8279fa0aa5d34766fe3493f68b70a1616b01491749d18940b0f,
pinned Qwen revision 2fc06364715b967f1860aea9cf38778875588b17.
No retraining, no changes to the saved Hugging Face model, no fallback on
targeted dot products. The preceding ternary reversible-score/quantum-softmax
track remains separate.

For nonzero real vectors a,b, amplitude preparation encodes

    (|0>|a/||a||> + |1>|b/||b||>)/sqrt(2).

A Hadamard on the branch qubit gives E[Z] = <a,b>/(||a|| ||b||).
Recover the signed dot product using actual sampled counts and independent
input norms; no host dot product enters the targeted path. A zero input
has zero norm product, still with a measured circuit. 256 features use
9 logical qubits, 128 use 8. Input state preparation is data-dependent
and not free; transpiled CX, depth, time, total shots and counts are reported.
This is not the previous reversible integer multiplication or quantum softmax.

The trained gains, 4-bit quantization, scales, temperatures, projections and
adapters are retained. The attention backend measures every allowed Q/K pair;
clipping, softmax and V aggregation remain classical. DeltaNet measures every
causal Q/K overlap and strictly causal K/K overlap. Its equivalent temporal
recurrence is

    u_t = beta_t [v_t - sum_{j<t} exp(sum_{r=j+1}^t g_r) (k_t^T k_j) u_j]
    y_t = sum_{j<=t} exp(sum_{r=j+1}^t g_r) (q_t^T k_j) u_j.

The host applies decay/write gates and maintains the innovation history.
This does not implement coherent persistent quantum memory or a quantum channel
for the whole recurrent state update. For a sequence of length T, each full
head needs T(T+1)/2 circuits and each delta head T^2. The simulator uses a
bounded CPU statevector backend only for <=10 qubits, not the wide toy circuits;
the pretrained backbone runs on CUDA. All target dots require actual shots.
No QPU execution or speedup is claimed.

## Run on LRZ

    export PYTHONPATH="$PWD/src:$PYTHONPATH"
    mkdir -p logs results
    .venv-qcenn/bin/python -m pytest -q tests/test_qwen35_measured.py
    CK=results/qwen35-hybrid-20261203-211247/training/trained.pt
    CUDA_VISIBLE_DEVICES=0 nohup .venv-qcenn/bin/python -u -m qcenn_qml.qwen35_measured \
      --checkpoint "$CK" --scope all --seq-len 2 --samples 1 \
      --shots 4096 --threads 16 --batch-circuits 32 --max-circuits 2048 \
      --output-dir results/qcenn24-measured-all-2tok \
      > logs/qcenn24-measured-all-2tok.log 2>&1 &

Use an allocated GPU and CPUs only. The first run is a two-token feasibility
experiment, not a language benchmark. Use --scope full or --scope delta for
ablation, or --layers 3 / --layers 0 for small independent smoke tests.
For a larger test use --seq-len 4 and explicitly raise --max-circuits, based
on the preflight requirement. --text-file accepts a separately prepared
evaluation text; --seed chooses fixed non-overlapping windows. Increase
shots independently to study sampling error. Fresh output directories only.
Report compares native, trained classical reference and measured hybrid on
the same input. It includes NLL, perplexity, teacher KL/agreement, complete
circuit resources and raw counts; the archive excludes weights. COMPLETE
means requested circuit coverage completed, not a quality pass. Generation
and long-context benchmarks are deliberately not attempted until this bounded
test establishes accuracy and cost. This experimental backend is not validated
on LRZ yet. The public/private HF reference V1 is unchanged.

Local mathematical cross-check of the temporal recurrence versus the sequential
matrix-state update on random FP32 tensors gave maximum absolute error
6.71e-8 using exact dot products. The actual Qiskit/Aer circuit and integrated
GPU smoke tests must still be executed on the qualified LRZ environment.
