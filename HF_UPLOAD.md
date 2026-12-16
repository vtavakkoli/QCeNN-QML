# Publishing QCeNN-Laya text checkpoints to Hugging Face

This folder contains the updated model card, an uploader and a launcher. All
commands use the QCeNN-QML project interpreter at .venv-qcenn/bin/python.
The uploader validates checkpoint/summary pairs before it stages any files.
Dry-run is the default; add --push to upload.

## 1. Update the checkout

From the QCeNN-QML repository root. If you are currently on the experimental branch, switch to main first:

~~~bash
git switch main
git pull --ff-only origin main
.venv-qcenn/bin/python -m pip install -U huggingface_hub hf_xet
~~~

## 2. Identify the experiment directory

The directory must contain both task outputs. For the reported eight-qubit run,
expected files include:

- AG News: ag.npz, ag-encoder.npz, ag-summary.json,
  ag-original.json and ag-fresh.json.
- Banking77: bank-hash.npz, bank-hash-summary.json,
  bank-hash-original.json and bank-hash-fresh.json.

Banking77 may instead use bank.npz and bank-summary.json if the SVD encoder
was selected. The AG News TF-IDF/SVD encoder is required and is checked against
the encoder_bytes value in the summary.

If OUT is still set in the same shell that ran both tasks:

~~~bash
printf 'OUT=%s\n' "$OUT"
ls -lh "$OUT"
~~~

If you opened a new shell, shell variables such as OUT are not retained. Select
the exact run directory:

~~~bash
ls -ltd results/text8-*
OUT="results/text8-REPLACE-WITH-YOUR-RUN-ID"
~~~

Alternatively, the uploader can select the newest complete results/text8-*
directory automatically by using --run-dir latest. It will report which
directory it selected. This avoids an empty or stale OUT variable.

## 3. Authenticate securely

Create a Hugging Face token with write access to vtava/QCeNN-Laya. Do not paste
the token into a source file or commit it to Git.

~~~bash
read -s -p "Hugging Face write token: " HF_TOKEN
printf '\n'
export HF_TOKEN
unset HF_HUB_OFFLINE
~~~

The uploader verifies that the token belongs to vtava. To use another account,
deliberately override --expected-user.

## 4. Validate before uploading

From the QCeNN-QML repository root:

~~~bash
.venv-qcenn/bin/python upload_hf.py \
  --run-dir "$OUT" \
  --qubits 8
~~~

If OUT is not set in the current shell, use:

~~~bash
.venv-qcenn/bin/python upload_hf.py \
  --run-dir latest \
  --qubits 8
~~~

Only 7 and 8 are accepted by --qubits. In particular, --qubits 88 is rejected
so an accidental extra digit cannot create a false 88-qubit publication path.

The dry run prints the resolved directory, every selected file, its size,
the source commit and the destination folder. It checks the checkpoint size
against the summary, the AG News encoder size, and the qubit metadata embedded
in checkpoints when present.

If validation says a checkpoint/summary pair is missing, inspect the resolved
directory. Do not rename files to make them pass: set --run-dir to the directory
that actually contains the run outputs. A complete run should contain both AG
News and Banking77 pairs in the same directory.

## 5. Publish

After the dry run has validated the expected files and the 8q destination,
repeat the same command with --push:

~~~bash
.venv-qcenn/bin/python upload_hf.py \
  --run-dir "$OUT" \
  --qubits 8 \
  --push
~~~

Or use the launcher, which resolves and calls .venv-qcenn/bin/python itself:

~~~bash
bash ./upload_hf.sh --run-dir latest --qubits 8 --push
~~~

The model card source is `hf_model_card/README.md`; the uploader publishes it as the Hugging Face repository's root `README.md`. Experiment artifacts
are committed under text-experiments/8q/<run-id>/. The uploader includes a
manifest with SHA-256 hashes, byte sizes, dataset revisions, seeds, shot count,
summaries and the source Git commit. It never uploads raw datasets, logs,
virtual environments or caches.

The uploader refuses to overwrite an existing run folder. Choose a new
--run-id or pass --overwrite-run only when intentionally replacing that run.

If the experiment used different shots or seeds, pass the actual values with
--shots, --split-seed and --fresh-seed. If the run was generated from a specific
commit, pass its exact SHA with --source-commit. The eight-qubit code state used for the reported run was commit
`fdf8fcaf4f78c1cd7042ddfd1e6a6e1b869d18ac`. If uploading the existing run
created from that checkout, pass `--source-commit fdf8fcaf4f78c1cd7042ddfd1e6a6e1b869d18ac`.
If you rerun the experiment from the updated main branch, omit this option so
the uploader records the current checkout's exact `HEAD`. Do not let a later
documentation-only commit replace the source revision that actually generated
the weights.

## 6. Repository and scientific scope

Target model repository: https://huggingface.co/vtava/QCeNN-Laya

The original Typed Decisions 1.0.0 files are retained. The text experiments are
task-specific hybrid classical-quantum classifiers. Their feature preparation,
fitting, state preparation and decoding are classical; the fixed decision
circuits are simulated using Qiskit Aer. No physical QPU result or quantum
advantage is claimed.


The root-level `upload_hf.py` is intentionally placed at the checkout root so the command cannot fail with `can't open file .../upload_hf.py`. The `upload_hf.sh` launcher also selects `.venv-qcenn/bin/python` automatically.
