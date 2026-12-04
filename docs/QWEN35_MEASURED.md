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


## Measured quantum softmax (QCeNN-24-QS)

The optional --softmax quantum mode retains the measured overlap backend and
replaces attention softmax on every selected full-attention layer. The default
--softmax classical preserves the earlier experiment. The frozen trained
checkpoint and HF reference are unchanged. DeltaNet has no attention softmax.

After measured Q/K scores, trained temperature scaling and clipping, encode
the score deficit d_i = round((max_j z_j - z_i) * 2^f) in an unsigned B-bit
register, with saturation at 2^B-1. The host shift is softmax-invariant.
Host computes no exponential weights or normalized softmax. Prepare a uniform
superposition over all allowed keys (no padding probability), QROM load d_i,
then apply a universal score-controlled RY angle 2 asin(exp(-d_i/2^(f+1)))
and uncompute QROM. Postselect flag 1. Conditional address frequencies equal
softmax of the encoded scores in the ideal infinite-shot limit. No precomputed
score-dependent exponential amplitudes or host softmax fallback. Host divides
accepted counts by their total as measurement decoding. Actual shot sampling
is required even for one allowed key. Zero accepted counts are a failure.
Report includes per-row codes, counts, accepted shots, quantization saturation,
encoding error, width, depth and CX. Tests check the ideal conditional
distribution, clean score workspace, invalid padded address and measured
counts. Finite fixed-point precision is explicitly an approximation.

Default B=8, f=4 (resolution 1/16, maximum gap 15.9375); B=10,f=5
gives finer 1/32 and maximum gap 31.96875 at greater gate cost. Logical width
is max(1,ceil(log2(number of allowed keys)))+B+1, at most 14 in this bounded
CPU statevector experiment. Full causal rows are processed together, not
independently normalized blocks. Four tokens and eight-bit codes need at
most 11 qubits. All 24 mixers at length 4 require 5,088 overlap circuits plus
192 softmax circuits = 5,280 circuits. At 65,536 shots, 346,030,080 total shots.

    .venv-qcenn/bin/python -m pytest -q tests/test_qwen35_quantum_softmax.py tests/test_qwen35_measured.py
    CUDA_VISIBLE_DEVICES=0 nohup .venv-qcenn/bin/python -u -m qcenn_qml.qwen35_measured \
      --checkpoint results/qwen35-hybrid-20261203-211247/training/trained.pt \
      --scope all --seq-len 4 --samples 1 --shots 65536 \
      --softmax quantum --softmax-bits 8 --softmax-fraction-bits 4 \
      --threads 32 --batch-circuits 32 --max-circuits 6000 --seed 42 \
      --output-dir results/qcenn24-qs-all-4tok \
      > logs/qcenn24-qs-all-4tok.log 2>&1 &

Use allocated resources and a fresh output directory. Compare matched input
and checkpoint with previous overlap-only run. The overlap RNG sequence is
preserved, and softmax uses a separate seed stream. Later hidden states and
therefore overlap inputs can differ. This is not an isolated same-logits
softmax ablation. Each measurement record includes its sample ID. It is not a fully quantum
LLM: measured scores are classical between circuits, input encoding,
normalization, value sums, adapters, MLPs, recurrent memory and output
probability metrics remain classical. Physical QPU and circuit-speedup claims
are not established. Integration and Aer tests await execution.


## QCeNN-24-QSV: fused quantum softmax and weighted values

Opt in with --softmax quantum --value-aggregation quantum. Both older modes
remain available. For each causal row and group of up to B components,
the score register is uncomputed by the softmax prefix, then reused for
value qubits. Let s_l=max_i |v_il|. A key-controlled RY(arccos(v_il/s_l))
encodes each normalized signed component in a qubit; a zero scale is encoded
as zero and decoded as exactly zero. Postselect the existing softmax flag.
The conditional Z expectation equals sum_i p_i v_il/s_l. The host decodes
the signed bit count times s_l, not classical p @ V. No candidate weighted
value fallback; actual counts are mandatory, including one-key rows.
Value rotations are input-dependent loading, not precomputed weighted sums.
Finite shots introduce additional value estimation noise. Attention weights
returned for API compatibility come from the pooled key histograms over
component groups; the candidate value output uses only its own measured bits.

Default 8-bit softmax and 8 value components/group reuse the existing
score register: no increase in logical width (11 at four tokens).
256 components require 32 groups per row. Four-token all-layer run:
5,088 overlap + 192*32=6,144 fused circuits = 11,232 circuits,
736,100,352 shots at 65,536 per circuit. Softmax and value resource counters
describe the SAME fused circuits, not two additional sets. The total counts
each physical circuit once. Score saturation counters in fused mode count
each encoding per group, rather than unique rows. Raw joint counts,
scales, component ranges, decoded values, original input scores and value
components, and key histograms are archived for independent post-run accuracy
analysis; no comparator is used as candidate input.
The archive is larger than before. The simulator remains CPU statevector
with explicit width bounds, and the backbone remains on CUDA.

    .venv-qcenn/bin/python -m pytest -q tests/test_qwen35_quantum_values.py tests/test_qwen35_quantum_softmax.py tests/test_qwen35_measured.py
    CUDA_VISIBLE_DEVICES=0 nohup .venv-qcenn/bin/python -u -m qcenn_qml.qwen35_measured \
      --checkpoint results/qwen35-hybrid-20261203-211247/training/trained.pt \
      --scope all --seq-len 4 --samples 1 --shots 65536 \
      --softmax quantum --softmax-bits 8 --softmax-fraction-bits 4 \
      --value-aggregation quantum --value-group 8 \
      --threads 32 --batch-circuits 32 --max-circuits 12000 --seed 42 \
      --output-dir results/qcenn24-qsv-all-4tok \
      > logs/qcenn24-qsv-all-4tok.log 2>&1 &

Use allocated resources and a fresh output directory. For a smaller smoke
test use --layers 3 --seq-len 2 --max-circuits 1024 (536 circuits).
This is a measured hybrid attention core, not a fully coherent single
Q/K/V-to-output circuit: measured Q/K scores and host scaling separate the
two circuit stages; the projections, adapters, MLPs, DeltaNet memory,
normalization, input loading and count decoding remain classical. The HF
reference and trained checkpoint are unchanged. No actual Aer or integrated
LRZ validation is claimed before execution.
