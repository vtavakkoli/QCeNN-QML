# Publishing QCeNN-Laya text checkpoints to Hugging Face

This folder contains the updated model card and uploader implementation. The repository root also provides `upload_hf.py` and `upload_hf.sh` entry points. All
commands use the QCeNN-QML project interpreter at .venv-qcenn/bin/python.
The uploader validates checkpoint/summary pairs before it stages any files.
Dry-run is the default; add --push to upload.

## 1. Update the checkout

From the QCeNN-QML repository root. If you are on the experimental branch, switch to main first:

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

The uploader automatically uses the token saved by `hf auth login` through
the Hugging Face Hub cache. Make sure the login is available to the same Unix
user and HF_HOME used by `.venv-qcenn/bin/python`. You can log in explicitly
with the project environment:

~~~bash
.venv-qcenn/bin/hf auth login
unset HF_HUB_OFFLINE
~~~

If you already ran `hf auth login` successfully with the same account and
cache, no token export is needed. The uploader prints the detected account
before attempting the upload. It still accepts `HF_TOKEN` or
`HUGGINGFACE_HUB_TOKEN` if you prefer an explicit token. The default expected
account is `vtava`; to use another account, deliberately override
`--expected-user`.

## 4. Update the public model card and inference files only

If the experiment artifacts are already on the Hub and you only want to refresh
the public README, standalone inference script and dependency file, use:

~~~bash
.venv-qcenn/bin/python qcenn_laya_hf_update/upload_hf.py --card-only
~~~

After reviewing the dry run, publish those public files without re-uploading
the experiment directory:

~~~bash
.venv-qcenn/bin/python qcenn_laya_hf_update/upload_hf.py --card-only --push
~~~

This also removes old cluster-specific `LRZ.md` and `lrz.sh` files from the
public model repository. It does not alter any experiment checkpoints.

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

Or use the root-level launcher, which always calls `.venv-qcenn/bin/python`:

~~~bash
bash ./upload_hf.sh --run-dir latest --qubits 8 --push
~~~

The root-level `upload_hf.py` is an entry point to the implementation in `qcenn_laya_hf_update/`. It requires `.venv-qcenn` and rejects system Python. The model-card source is `qcenn_laya_hf_update/README.md`; the uploader publishes it as the Hugging Face repository's root `README.md`. Experiment artifacts
are committed under text-experiments/8q/<run-id>/. The uploader includes a
manifest with SHA-256 hashes, byte sizes, dataset revisions, seeds, shot count,
summaries and the source Git commit. It never uploads raw datasets, logs,
virtual environments or caches.

The uploader refuses to overwrite an existing run folder. Choose a new
--run-id or pass --overwrite-run only when intentionally replacing that run.

If the experiment used different shots or seeds, pass the actual values with
--shots, --split-seed and --fresh-seed. If the run was generated from a specific
commit, pass its exact SHA with --source-commit. The eight-qubit code state that
was available when the results in TEXT8.md were produced was commit
fdf8fcaf4f78c1cd7042ddfd1e6a6e1b869d18ac. If this is the exact checkout used
for your run, include --source-commit fdf8fcaf4f78c1cd7042ddfd1e6a6e1b869d18ac;
otherwise use the actual commit recorded by git rev-parse HEAD from the run
checkout. Do not let a later documentation-only commit replace the experiment's
source revision in the manifest.

## 6. Repository and scientific scope

Target model repository: https://huggingface.co/vtava/QCeNN-Laya

The original Typed Decisions 1.0.0 files are retained. The text experiments are
task-specific hybrid classical-quantum classifiers. Their feature preparation,
fitting, state preparation and decoding are classical; the fixed decision
circuits are simulated using Qiskit Aer. No physical QPU result or quantum
advantage is claimed.
