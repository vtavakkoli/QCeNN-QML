# Extended measured operator experiment

New independent runner: qcenn_qml.qwen35_extended. Uses the exact frozen
trained QCeNN-24 checkpoint. Earlier QSV runner is unchanged. This first
operator-isolation study uses classical QCeNN attention and untargeted delta
cores rather than repeating the expensive QSV baseline. Only selected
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
  RMSNorm modules, not Q/K norms, gated DeltaNet norm or final norm.
- MLP: every gate/up/down projection output is measured using signed
  overlap circuits with original frozen weights. Host SwiGLU activation
  and elementwise multiplication remain classical. This is full-width
  selected-layer projection conversion, not full quantum MLP.
- LM head: a deterministic random vocabulary subset (independent of
  predictions and labels) is projected by measured dot products. No
  exact full-logit fallback. Report subset RMSE and agreement; never
  compute full-vocabulary perplexity from subset logits. Full vocabulary
  can be explicitly requested with a sufficient budget, but expensive.

Amplitude loading, host scaling, counts, recurrence history, and other
untargeted operators remain classical. Up to 14 logical qubits only.
Resource cost per delta layer H*(T^2+2*T*D_v). MLP T*(2*I+D_hidden).
Norm 2*T. Head T*subset_size. Preflight rejects insufficient budget.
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
      --checkpoint "$CK" --operator-layers 3 --norm --seq-len 2 --shots 65536 \
      --output-dir results/qcenn24-norm-l3 > logs/qcenn24-norm-l3.log 2>&1 &
    CUDA_VISIBLE_DEVICES=2 nohup .venv-qcenn/bin/python -u -m qcenn_qml.qwen35_extended \
      --checkpoint "$CK" --operator-layers 3 --mlp --seq-len 2 --shots 65536 \
      --max-circuits 30000 --output-dir results/qcenn24-mlp-l3 \
      > logs/qcenn24-mlp-l3.log 2>&1 &
    CUDA_VISIBLE_DEVICES=3 nohup .venv-qcenn/bin/python -u -m qcenn_qml.qwen35_extended \
      --checkpoint "$CK" --head-size 128 --seq-len 2 --shots 65536 \
      --output-dir results/qcenn24-lm-head128 > logs/qcenn24-lm-head128.log 2>&1 &

Use only allocated GPUs and CPU threads, or run sequentially on GPU 0.
Tests and actual integrated execution must pass on LRZ; no verified
new results yet. Each report and raw counts are archived in
research-results.zip, including failure evidence after execution begins.
