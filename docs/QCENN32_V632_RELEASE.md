# Frozen V6.3.2 FastEval-50 and model publication

The real V6.3.2 checkpoint has a 63-token + OTHER vocabulary. Standard letter
labels are not represented. Do not equate OTHER with any particular token or
invent an accuracy. The unchanged checkpoint is evaluated on the *same*
V6.2.2 five-task 50-question manifests, with three explicitly separated
protocols: standard letter eligibility, numeric answer-label diagnostic,
and mean bucket log-likelihood of answer text. Numeric prompts retain only
their last two encoded token IDs and may be identical; report context
collisions and chance accuracy. Option text likelihood is a teacher-forced
two-token-context diagnostic, not standard instruction-following or full
coherent multi-token reasoning. Exact Born probabilities are not actual
measured Aer benchmark circuits. No training or test selection.

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" scripts/release_qcenn32_v632.py fast-eval \
      --run results/qcenn32-v632-full \
      --questions results/qcenn32-v622-full/benchmark-data/questions.json \
      --output-dir results/qcenn32-v632-fast50 --device cpu --threads 4

The evaluation is small; it uses only CPU by default to avoid interfering
with V6.3.3. Do not compare the numeric/option results directly to old
letter scores. If questions.json is not available, recover it from the
original run; a new sample is not a paired comparison.

To export a release (no raw dataset or teacher distribution files):

    "$PY" scripts/release_qcenn32_v632.py export \
      --run results/qcenn32-v632-full \
      --fast-eval results/qcenn32-v632-fast50/summary.json \
      --output-dir results/qcenn32-v632-hf

Hugging Face write credentials are required for publication. Authenticate
locally using the Hugging Face CLI, not a pasted token in chat.

    hf auth login
    hf upload vtava/QCeNN-LM-v6.3.2 results/qcenn32-v632-hf . --repo-type model

Alternatively, export to a fresh directory with --upload. It checks the
authenticated destination owner and will not overwrite an existing
repository unless --update-existing is explicitly provided. Review the
README and license before publishing. Custom inference uses infer.py and
the original hash-verified NPZ (no pickle); not Transformers AutoModel.
