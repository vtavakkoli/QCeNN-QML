# LRZ | QCeNN-Laya 0.9.0

From the repository root, prepare an isolated environment on a machine with package access and a Python 3.12 installation. Keep the environment accessible from the compute node. Avoid reusing the GPU Aer environment from the hybrid experiments.

```bash
python3.12 -m venv "$HOME/.venvs/laya090"
source "$HOME/.venvs/laya090/bin/activate"
python -m pip install -r laya-v090/requirements.txt
```

On an already allocated LRZ node such as qlm2, run the following from the repository root. The full experiment runs offline after installation.

```bash
source "$HOME/.venvs/laya090/bin/activate"
bash laya-v090/lrz.sh
```

On a Slurm cluster use the following alternative from the same directory with the environment activated. Add your site's account and partition flags if required.

```bash
sbatch --export=ALL laya-v090/lrz.sh
```

The launcher requests one node and three CPU threads for 30 minutes on Slurm. These 6–8 qubit statevectors contain just 64–256 amplitudes. The current implementation parallelizes the three widths on CPU and has no GPU backend. It does not use a 320-thread / eight-GPU allocation. The time limit is a starting estimate. A direct run uses the current allocation.

For a quick check on a compute node before retraining, run

```bash
(cd laya-v090 && LAYA_QUBITS=7 python checks.py && python predict.py example.json --width 7)
```

The full script prints a new run directory under laya-v090/runs/. To change it, pass a fresh absolute directory as the first argument to lrz.sh. Inspect lrz.log and replay/w7/results/summary.csv inside that directory. The script checks SHA-256 digests, runs the three circuit tests, exports example.qasm, trains the five models, evaluates them and compares counts and decisions. See replay/w*/train.log and test.log for progress.

An exact reproduction ends with REPLAY_MATCH. The seven-qubit soft-target model scored 72.85% official accuracy and 79.75% teacher agreement. Different numerical libraries or simulator versions can change counts. A mismatch exits nonzero and preserves the outputs for inspection. Reproducibility does not imply passing the earlier teacher fidelity targets. None of these models passed both targets. See the accompanying PDF and README for methods and limitations.

## Live and final evaluation

The launcher automatically prefers the repository's existing .venv-qcenn/bin/python when present. Check compatibility with requirements.txt first. The launcher installs nothing. From a compute node in the repository root run

```bash
nohup bash laya-v090/lrz.sh > laya090.log 2>&1 &
tail -f laya090.log
```

Open the printed evaluation.html on a mounted filesystem. It refreshes every five seconds, shows each worker's progress and adds results as widths finish. metrics.csv contains the measured scores. EVALUATED indicates that the rows are available. Confirm REPLAY_MATCH separately in the log. If a run fails, its last progress snapshot may still say RUNNING. Use the job exit status and log to check completion.

To regenerate the reference comparison directly without training, run

```bash
.venv-qcenn/bin/python laya-v090/dashboard.py laya-v090/verified /tmp/laya090-report
```
