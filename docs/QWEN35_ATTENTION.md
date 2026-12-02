# Qwen3.5-0.8B: full-attention QCeNN replacement

This is an experimental pretrained hybrid LLM extension, not a fully quantum
Qwen implementation. It preserves native pretrained Q/K/V/O, Q/K normalization,
RoPE, attention output gate, residuals, MLPs, embedding and LM head. The 18
Gated DeltaNet layers stay native; the six full-attention kernels at zero-based
layers 3, 7, 11, 15, 19, 23 are candidates.

The existing signed ternary QCeNN attention primitive is extended to stream up
to 256 features using reversible signed additions and QROM. Keys are grouped
into blocks of at most eight, not truncated: accepted counts are multiplied by
block size before normalization across the entire causal context. A universal
exponential rotation uses exp(min(score, cap)-cap); upper clipping is intentional,
and the exact mode uses the identical clipped probability distribution.
Q/K quantization uses a per-vector RMS threshold; V stays pretrained and the
weighted vector is aggregated classically. This is measured-index hybrid
attention, not a coherent full-dimensional value-vector output.

## Environment

Use a separate Python environment if your Qaptiva environment pins older
Transformers versions. Install the project and teacher dependencies:

```bash
python -m pip install -e '.[teacher,test]'
python -m pip install 'transformers>=5.2,<6' 'datasets>=3,<5'
```

Qwen3.5 requires Transformers with Qwen3.5 support. First run the float control:
it checks the eager kernel hook and should closely match native attention.
The model is downloaded from Hugging Face; text-only inference loads the
official conditional-generation checkpoint without passing images.

```bash
python -m pytest -q tests/test_qwen35_attention.py
python -m qcenn_qml.qwen35_attention --mode float-control --samples 1 --seq-len 16 --stage-counts 6 --output-dir results/qwen35-float-control
```

## Full-width screening (classical circuit-probability emulator)

```bash
python -u -m qcenn_qml.qwen35_attention --mode exact --features 256 --dataset wikitext --samples 16 --seq-len 64 --individual --generate 12 --output-dir results/qwen35-exact
```

All six cumulative replacement stages and individual layer tests run by default
with --individual. Use a held-out text file or the WikiText-2 test split; the
embedded demo is only a smoke test. The experiment is zero-shot: no tuning,
no fallback. A failed stage is recorded, not silently reverted. Temperature,
RMS threshold and score cap can be screened on separate calibration text,
then frozen for the final held-out test.

## Measured QCeNN circuit smoke and full-width feasibility

```bash
python -u -m qcenn_qml.qwen35_attention --mode shot --features 4 --layers 3 --stage-counts 1 --samples 1 --seq-len 4 --shots 1024 --max-circuits 64 --output-dir results/qwen35-shot4
python -u -m qcenn_qml.qwen35_attention --mode shot --features 256 --layers 3 --stage-counts 1 --samples 1 --seq-len 4 --shots 4096 --max-circuits 64 --output-dir results/qwen35-shot256
```

These use the existing coherent.execute Qiskit/Aer simulation backend, not
physical QPU access. Full-width circuit construction/transpilation can be very
expensive. Increase feature count gradually (4, 16, 64, 256). For a minimal
all-six-layer measured run use --stage-counts 6 --seq-len 4 --samples 1
--max-circuits 192 (one block per causal row, 8 heads, 6 layers, 4 positions).
Zero postselection is an explicit failure, never an exact/native substitution.
No cache, padding, or multimodal inputs are evaluated.

## Evidence

report.json contains checkpoint revision, software versions, source provenance,
baseline/candidate NLL and perplexity, teacher-to-candidate KL, next-token top-1
agreement, local attention NMSE, circuit count, logical width, shot acceptance,
elapsed evaluation time (including native local comparator), and optional greedy
continuations. The exploratory gate defaults to delta NLL <= 0.1 and agreement
>= 0.8; it is not an established scientific acceptance standard. No results,
speedup, QPU feasibility, or successful conversion are claimed until measured.
The exact emulator must never be described as measured quantum execution.
