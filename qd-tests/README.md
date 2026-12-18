# QCeNN-QDiffusion V8.9 study

The [launcher](setup_qdiffusion.py), evaluation code and controls are tracked in this repository. An existing QDiffusion-study directory can stay where it is. This launcher runs in the current repository and never creates, switches or resets a Git worktree.

Already have the paper checkpoint or a running dense simulation? Go to [Linked statevector verification](#linked-statevector-verification).

## Pull and run on LRZ

Run from the existing repository. The Python launcher uses QDIFF_PY, PY, the repository's .venv-qcenn/bin/python, or the interpreter invoking it, in that order. Use an allocated compute node for training. A first online run downloads public input files. No publication or upload is performed.

```bash
cd ~/research/QCeNN-QML
git switch main
git pull --ff-only origin main
python3 qd-tests/setup_qdiffusion.py check
python3 qd-tests/setup_qdiffusion.py smoke
```

A successful smoke run ends with `COMPLETED smoke computation` and writes `results/qdiffusion-smoke/summary.json`. This is a pipeline diagnostic. It does not establish language quality or successful whole-circuit execution.

If main is already checked out elsewhere, use that checkout. To keep the current checkout untouched, a fresh clone into a new directory also works. Set QDIFF_PY to the absolute path of your existing environment's Python in that case.

## Environment

Use Linux with Bash, Git, curl, timeout, flock and sha256sum. The CPU reference environment uses Python 3.12, PyTorch 2.10.0, Transformers 5.25.1, PyArrow 26.0.1, NumPy 2.5.5, Qiskit 2.6.1 and Aer 0.18.2. If a package is missing, use the same interpreter for installing dependencies and launching the study. Select a CUDA-compatible PyTorch build first on the GPU node.

```bash
export QDIFF_PY="$PWD/.venv-qcenn/bin/python"
"$QDIFF_PY" -m pip install -r qd-tests/requirements.txt
python3 qd-tests/setup_qdiffusion.py setup
```

For a new CPU-only environment, create the environment and install PyTorch before the previous commands.

```bash
python3 -m venv .venv-qcenn
.venv-qcenn/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Plans

| Command argument | Work performed |
| --- | --- |
| `setup` | Verify the SHA-256 manifest and check the runtime |
| `check` | Run the V8.9 unit tests and the readout, control and scoring tests offline |
| `smoke` | Fit three four-step CPU controls on 96 training prompts, then evaluate held-out inputs, WikiText windows and short generations |
| `pilot` | Fit six CPU configurations at seeds 890–892 and score five checkpoints on seven FastEval-50 panels |
| `final` | Fit 40 models across five seeds, compare teacher-free and distilled runs, score all seven panels and attempt a separate 32-wire Aer verification |

Each plan has a separate default output directory under `results/qdiffusion-PLAN`. Python accepts `--out /path/to/dir` for an explicit location and ignores inherited OUT. The lower-level `bash qd-tests/run.sh PLAN` accepts PY and OUT directly. Run one controller per output directory. Restart the same command after an interruption to reuse completed fits. The controller protects incomplete fits in timestamped directories. If a plan or the verified code changed, select a fresh output directory to keep the old results.

## V8.9.1 parallel continuation on one LRZ node

Use this optional helper for a **running** V8.9 final study after the 20 teacher-free fits and teacher cache are complete. Leave the original terminal and process running. From a second shell in the same allocation, use the same Python environment and GPU visibility. The following example assumes eight allocated, visible GPUs and the default output directory.

```bash
cd ~/research/QCeNN-QML
git pull --ff-only origin main
P="$PWD/.venv-qcenn/bin/python"
"$P" qd-tests/parallel.py check --gpus 8
```

Once the check prints READY, start one helper. The GPU count includes the original process. The check and the helper verify the source manifest, plan, CUDA device order, teacher targets, and all finished checkpoints. Each command accepts `--out` for a nondefault campaign path.

```bash
mkdir -p logs
nohup "$P" -u qd-tests/parallel.py assist --gpus 8 >> logs/qdiffusion-parallel.log 2>&1 &
echo "Helper PID $!"
tail -f logs/qdiffusion-parallel.log
```

In a separate shell, or after leaving tail with Ctrl+C, monitor progress with

```bash
watch -n 30 .venv-qcenn/bin/python qd-tests/parallel.py status
nvidia-smi
```

With a primary on logical CUDA 0, seven workers use 1–7 for independent fits in reverse order. Each worker sees one assigned device locally as CUDA 0. The helper uses only visible GPUs, so preserve any scheduler mask. Omit `--gpus` to use up to eight visible devices. Confirm these GPUs are in your allocation and available before starting. CPU library threads default to one per worker. On a 320-thread allocation, `--threads 40` allows up to 40 library threads per helper for evaluation. This is a ceiling. Training retains the one-thread setting, batch size, seeds, objective, 8,192 updates and validation schedule of the original experiment. Allocating more CPU threads can slow down GPU workloads.

The original process keeps its live model, optimizer and random state. No signals are sent to it. V8.9 stores a validation-selected model without optimizer state, so a stopped fit cannot be restarted at an arbitrary step. If **the original process has already exited**, inspect its log first. After correcting any failure, restart `python3 qd-tests/setup_qdiffusion.py final` in the same environment with the original device and output path. That controller reuses completed fits and archives then retrains an incomplete fit. Attach the helper once the original controller is running again. Never remove lock files or start a second final controller while one is running.

The helper leaves the first unfinished task to the original controller. It writes under `results/qdiffusion-final/.parallel/workers-*/` with a session manifest and per-job worker.log files. It publishes only completed fits with matching identities and SHA-256 digests. The original controller skips them. If it catches up during a helper fit, the original wins and the helper keeps its private result. Duplicate work near the end is possible. Keep the entire output tree, including .parallel. On filesystems without exclusive rename, a published fit is a relative symlink to its completed worker directory. Use the status command to count canonical fits.

All 40 checkpoints must pass verification before the helper scores held-out inputs. Helpers also run generation, history tests and the seven FastEval-50 panels. The original controller still runs its diagnostics, writes the final summary and performs the separate CPU Aer check. Helper completion alone is not a scientific result. Monitor the original log and inspect the summary and both circuit reports as described below.

If a helper fails, inspect the reported worker log. The original process continues independently. Repeat the assist command after the failed helper and its children exit. Each helper subprocess has a configurable timeout in seconds (default 43200). The helper requires Linux, a readable local controller in /proc and a shared filesystem with working flock and hard links.

## Full study

By default this campaign uses one visible GPU sequentially for training and scoring. It does not request an allocation. The whole-circuit MPS audit uses the CPU and can exceed memory or time budgets. The 40 checkpoints alone require several GiB. Keep the results on persistent storage and retain the log.

```bash
mkdir -p logs
export DEVICE=cuda:0
export AER_SECONDS=7200
nohup python3 qd-tests/setup_qdiffusion.py final > logs/qdiffusion-final.log 2>&1 &
echo "PID $!"
tail -f logs/qdiffusion-final.log
```

The study uses 8,192 training prompts, 512 validation and 512 test prompts, a context of 192 tokens and an eight-token block. The four designs are linked diffusion, independent readout, a separately trained stochastic memory control and causal training. Each uses 8,192 updates per seed. The teacher cache uses 131,072 training targets with top-64 probabilities and a residual bin. The student uses the frozen SmolLM2 input table. Training is hybrid with a classical differentiable circuit contraction, a classical optimizer and classical input preparation. The dephased control has no coherent exporter. No QPU execution or quantum advantage is claimed.

The program writes `summary.json` before the separate whole-circuit MPS audit. The original Linked attempt timed out (exit 124). A separate bond-128 MPS retry exceeded all three marginal tolerances before sampling. The [dense check](#linked-statevector-verification) avoids bond truncation and has separate outputs. Inspect the original MPS attempts with the following commands.

```bash
R=results/qdiffusion-final
jq '.kd0.pairs["linked-dephased"], .distillation_delta.linked' "$R/summary.json"
cat "$R"/kd{0,35}/fast-stats.txt
for a in independent linked; do
  d="$R/kd0/$a-890"
  echo "$a"
  if test -s "$d/circuit-status.json"; then
    jq . "$d/circuit-status.json"
    if jq -e '.status == "PASSED"' "$d/circuit-status.json" >/dev/null && test -s "$d/circuit-report.json"; then
      jq '{agreement, full_circuit_executed, invalid_shots, full_marginal}' "$d/circuit-report.json"
    fi
  else
    echo "No MPS status yet"
  fi
done
```

To repeat **both** MPS checks, first back up the original status files, logs and reports. The wrapper writes into the same directories. Run `PY="$PWD/.venv-qcenn/bin/python" AER_SECONDS=14400 bash qd-tests/verify.sh "$R/kd0"`. A pass concerns the declared test query. Separately inspect the paired losses, prompt sensitivity, token repetitions, termination, and performance against the smoothed unigram.

## Linked statevector verification

Use [verify_linked_statevector.py](verify_linked_statevector.py) for the paper's teacher-free Linked seed 890. It compares the analytical law with a **double-precision CPU Aer statevector** and 512 terminal shots for one prompt, “Explain quantum computing in simple words.” It runs offline, skips training and writes a new directory. No GPU or physical QPU is involved. The original MPS reports stay in place.

### Already running on LRZ

Keep the current process and its script in place. If you launched the standalone copy using the original log name, run the following from the repository root. For a different log, replace the first line with its path.

```bash
LOG=logs/linked-statevector.log
tail -f "$LOG"
```

Use one `tail`. The message `nohup: ignoring input` is normal. `AER_START` reports the compiled circuit and requested settings. Aer may be silent until the simulation returns. Press Ctrl+C to leave the foreground log viewer. A running job needs no restart when this script is added to Git. Wait for it to finish before changing the checkout. See [Inspect the dense result](#inspect-the-dense-result).

### Start a new check

From the repository root, use the existing study environment and run the small offline checks first. The CLI smoke test uses 17 wires. The test suite also compares a 20-wire linked circuit with an independent enumeration. Both use synthetic inputs.

```bash
cd ~/research/QCeNN-QML
PY="$PWD/.venv-qcenn/bin/python"
V=qd-tests/verify_linked_statevector.py
"$PY" "$V" --smoke --threads 2
"$PY" -m pytest -q tests/test_qdiffusion_statevector.py
```

For the 32-wire run, retain `candidate.pt`, `training.json` and `tokenizer/` in `results/qdiffusion-final/kd0/linked-890/`. The loader checks the training manifest and tokenizer. The verifier also requires checkpoint SHA-256 `aa051d527d8d8b702e3284186b9f96a893626529d14651da36f01a2cc0d8ff5c`. Training the same seed again may produce a different hash.

Request at least **128 GiB of RAM** and 32 CPU threads for the example below. The state alone uses 64 GiB. The script checks for at least 96 GiB of detected headroom. Host memory in the log can exceed the job allocation. Check the scheduler limits and reduce `--threads` if needed. The allocation wall time applies. `AER_SECONDS` belongs to the MPS wrapper.

```bash
mkdir -p logs
LOG=$(mktemp logs/linked-statevector.XXXXXXXX.log)
nohup "$PY" -u "$V" --threads 32 >"$LOG" 2>&1 &
PID=$!
printf 'PID %s  Log %s\n' "$PID" "$LOG"
tail -f "$LOG"
```

### Inspect the dense result

Keep `LOG` set to the file for this run. The `RESULTS` line identifies its unique output directory. In a new shell, first set `LOG` to the path printed at launch.

```bash
D=$(sed -n 's/^RESULTS //p' "$LOG" | tail -n 1)
if test -n "$D" && test -s "$D/status.json"; then
  jq . "$D/status.json"
  if test -s "$D/circuit-report.json"; then
    jq '{status, agreement, checkpoint_sha256, script_sha256, backend,
         logical_qubits, depth_before_measurement, gates_before_measurement,
         full, full_tolerance, shots, invalid_shots, marginal_tv,
         digit_threshold, compile_seconds, simulation_seconds}' "$D/circuit-report.json"
  fi
else
  tail -n 20 "$LOG"
fi
```

| Status | Interpretation |
| --- | --- |
| `STARTED` | No terminal status yet. After a scheduler kill it can stay here. Check the log and job state. |
| `ERROR` | Inspect the exception and log. Failures before creating the results directory appear only in the log. |
| `DISAGREEMENT` | The simulation returned and a numerical or shot check failed. |
| `PASSED` | All comparisons passed for this query and checkpoint. This does not measure language quality. |

The full comparison uses all 65,536 codes, padding the 49,152-token analytical law with zeros. Total variation, invalid mass and normalization error must each be below `1e-6`. The 512 shots must include zero invalid codes. Each of four digit TVs against the analytical marginal must be at most `2 * sqrt(16 / 512)`. This protocol differs from the original MPS comparison with 8,192 reference draws. Preserve `status.json`, `circuit-report.json` (including raw counts), `marginals.npz` (arrays `aer` and `analytical`) and the log. Compare `script_sha256` with `sha256sum qd-tests/verify_linked_statevector.py` when checking provenance.

The dense verifier is separate from the training [manifest](SHA256SUMS). Its report records its own source hash. The default 40-fit plan never launches this memory-intensive follow-up.

## Input data and single-model FastEval

The source hashes in [SHA256SUMS](SHA256SUMS) cover the companion, tests and relevant model files from commit c75ef83c689b3c02c0628347a36dcb569a7a784e. Matching file contents let later documentation and launcher changes coexist with a fixed model. Each run records the checkout revision, manifest and library versions. The datasets and model weights are excluded from Git. Use SMOL_DIR, DOLLY_FILE and WIKI_FILE to supply the pinned files on a node without outbound access. SMOL_DIR must include the model.safetensors, configuration and tokenizer files of HuggingFaceTB/SmolLM2-135M-Instruct, revision 12fd25f77366fa6b3b4b768ec3050bf629380bac. Dolly uses revision bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a. WikiText uses the raw WikiText-2 test parquet at revision f776294184f13b8ff2337b3841cf9269a6216d1e.

The seven benchmark panels use fixed revisions and ordered item hashes from [panel_ids.json](panel_ids.json). The controls measure how much the scores change when the question is absent or replaced. Truncation can make the original and replaced prefixes identical. To prefetch panels, run the first three commands on an online host. For a single existing native checkpoint with default answer encoding, run all five.

```bash
export PY="$PWD/.venv-qcenn/bin/python"
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/examples:$PWD/qd-tests"
"$PY" qd-tests/fast.py results/qdiffusion-final --prepare-only
"$PY" qd-tests/fast.py results/qdiffusion-final --one results/qdiffusion-pilot/linked-890
"$PY" qd-tests/fast_stats.py results/qdiffusion-pilot/linked-890
```

The explicit single-checkpoint command replaces that checkpoint's FastEval reports. Keep downloaded questions and model weights private. See the [research license](../LICENSE), [attribution](../NOTICE.md) and [citation](../CITATION.cff).

QCeNN-QML — Vahid Tavakkoli (2026)
https://github.com/vtavakkoli/QCeNN-QML
