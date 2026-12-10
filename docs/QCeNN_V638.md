# V6.3.8 quality-first fast experiment

Fresh training, same fixed 16-qubit segmented verification as V6.3.7. A deterministic train-only four-gram backoff prior (unigram smoothing 0.5, backoff strengths 8/8/8) binds conditional RY angles from the last three observed bytes. The trainable residual includes full-byte readout tables, recurrent memory and a regularized residual objective; quantum/classical controls share the same prior and parameter count. Prior-only is a required additional baseline and a quality gate (0.001 NLL improvement). No held-out labels are used to construct the prior; training targets are included in prior estimation, so training NLL is not unbiased. This is a hybrid classical-input / quantum-readout model, not an autonomous coherent multi-byte circuit. Any gain over old trigram alone is not quantum advantage. 

Default 32/128 training contexts, 512 steps, two seeds, tree depth 3, 10 trials; full 4096-byte evaluation retained. No guarantee of improved held-out NLL. Use new output directory. Deadline and allocation protections inherited from V6.3.7. 320 verification contexts, 16,384 shots, four conditional bytes per path. 

```bash
PYTHONPATH=src:scripts timeout -k 5s 120s .venv-qcenn/bin/python -m pytest -q tests/test_qcenn32_v638.py
.venv-qcenn/bin/python -u experiments/launch_qcenn32_v638.py --root results/qcenn32-v638-smoke --synthetic --gpus 1 --cpus 8 --contexts 8 32 --data-context 32 --steps 4 --batch 8 --replicates 1 --targets 4 --train-examples 32 --val-examples 8 --test-examples 8 --probe-contexts 2 --generation-contexts 2 --generate-bytes 8 --aer-contexts 2 --aer-workers 2 --aer-threads 2 --total-timeout 600
mkdir -p logs
nohup .venv-qcenn/bin/python -u experiments/launch_qcenn32_v638.py --gpus 8 --cpus 1000 --aer-workers 1000 --aer-threads 4 --contexts 32 128 --steps 512 --batch 128 --replicates 2 --tree-depth 3 --aer-contexts 320 --aer-shots 16384 --aer-bytes 4 > logs/v638-full.log 2>&1 &
```
