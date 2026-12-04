# Extended measured operator experiment

New independent runner: qcenn_qml.qwen35_extended. Uses the exact frozen
trained QCeNN-24 checkpoint. Earlier QSV runner is unchanged. By default this
operator-isolation study uses classical QCeNN attention and untargeted delta
cores rather than repeating the expensive QSV baseline. --qsv-layers enables
fused measured attention on explicitly selected full-attention layers; it
composes with all new operator flags. Only selected
operators are measured. No additional training or hardware claim.

- DeltaNet: measured Q/K and K/K coefficients, plus a measured signed
  inner product for every innovation component and every state readout
  component. The innovation vector includes the original v_t term and
  previous innovation history, weighted by decay and beta. Host constructs
  coefficients and stores the measured innovation history. This is a
  compressed temporal state-update representation, not a persistent
  coherent quantum memory. It does not allocate the full matrix S.
- Decoder RMSNorm: uniformly superpose coordinate indices, apply raw
  signed amplitude rotation, measure the squared-amplitude probability
  to estimate mean square. Host reciprocal square root, epsilon and
  learned gain remain classical. Targets the selected decoder's two
  RMSNorm modules, not Q/K norms or gated DeltaNet norm. --final-norm
  also measures the text model's final RMSNorm moment.
- MLP: every gate/up/down projection output is measured using signed
  overlap circuits with original frozen weights. With --quantum-swiglu,
  also measure the signed gate/up product times sigmoid via separate raw
  value rotations and an input-independent 8-bit sigmoid rotation. The
  code represents [-8,7.9375] at resolution 1/16, with explicit clipping.
  The joint observable Z_gate Z_up 1_flag gives the signed activation
  expectation, rescaled by per-row input scales. No host SwiGLU in the
  selected MLP when enabled. Without the flag SwiGLU remains classical.
- LM head: a deterministic random vocabulary subset (independent of
  predictions and labels) is projected by measured dot products. No
  exact full-logit fallback. Report subset RMSE and agreement; never
  compute full-vocabulary perplexity from subset logits. Full vocabulary
  can be explicitly requested with a sufficient budget, but expensive.

Amplitude loading, host scaling, counts, recurrence history, and other
untargeted operators remain classical. Up to 14 logical qubits only.
Resource cost per delta layer H*(T^2+2*T*D_v). MLP T*(2*I+D_hidden).
Norm 2*T (final norm adds T). Optional measured SwiGLU adds T*I and
requires 11 qubits. Head T*subset_size. Preflight rejects insufficient budget.
Use separate stage outputs to locate failure and quantify cost. Native
Qwen and exact trained QCeNN reference are computed independently for
comparison. No reference output is used as candidate input.

    .venv-qcenn/bin/python -m pytest -q tests/test_qwen35_extended.py
    CK=results/qwen35-hybrid-20261203-211247/training/trained.pt
    CUDA_VISIBLE_DEVICES=0 nohup .venv-qcenn/bin/python -u -m qcenn_qml.qwen35_extended \
      --checkpoint "$CK" --delta-layers 0 --seq-len 2 --shots 65536 \
      --max-circuits 20000 --output-dir results/qcenn24-delta-state-l0 \
      > logs/qcenn24-delta-state-l0.log 2>&1 &
    CUDA_VISIBLE_DEVICES=1 nohup .venv-qcenn/bin/python -u -m qcenn_qml.qwen35_extended \
      --checkpoint "$CK" --operator-layers 3 --norm --final-norm --seq-len 2 --shots 65536 \
      --output-dir results/qcenn24-norm-l3 > logs/qcenn24-norm-l3.log 2>&1 &
    CUDA_VISIBLE_DEVICES=2 nohup .venv-qcenn/bin/python -u -m qcenn_qml.qwen35_extended \
      --checkpoint "$CK" --operator-layers 3 --mlp --quantum-swiglu --seq-len 2 --shots 65536 \
      --max-circuits 40000 --output-dir results/qcenn24-mlp-l3 \
      > logs/qcenn24-mlp-l3.log 2>&1 &
    CUDA_VISIBLE_DEVICES=3 nohup .venv-qcenn/bin/python -u -m qcenn_qml.qwen35_extended \
      --checkpoint "$CK" --head-size 128 --seq-len 2 --shots 65536 \
      --output-dir results/qcenn24-lm-head128 > logs/qcenn24-lm-head128.log 2>&1 &

Use only allocated GPUs and CPU threads, or run sequentially on GPU 0.
Tests and actual integrated execution must pass on LRZ; no verified
new results yet. Each report and raw counts are archived in
research-results.zip, including failure evidence after execution begins.

Verified native source contract: Transformers v5.25.1 Qwen3_5RMSNorm uses
module.eps and (1 + weight.float()) gain; Qwen3_5MLP uses gate/up/down
projections and SiLU; final norm is model.model.language_model.norm.

Each new operator also records local RMSE, MAE, relative RMSE and worst
absolute error against an independent exact local calculation, after its
measured result has been produced. These diagnostics never feed the candidate
and their runtime is included. The recurrence algebra independently matched a
sequential matrix-state reference locally (max absolute FP32 error 1.49e-8).
The Qiskit/Aer tests cannot be run in the editing environment; the supplied LRZ
preflight remains required.
