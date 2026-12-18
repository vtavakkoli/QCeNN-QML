---
license: other
license_name: qcenn-qml-noncommercial
license_link: LICENSE
language:
  - en
tags:
  - quantum-computing
  - qiskit
  - text-classification
  - intent-classification
  - reproducibility
  - research
datasets:
  - LocalLLaMA/typed-decisions
  - fancyzhx/ag_news
  - PolyAI/banking77
---

# QCeNN-Laya

**Task-specific quantum decision circuits for structured decisions and English text classification.**

QCeNN-Laya is an experimental research release from [QCeNN-QML](https://github.com/vtavakkoli/QCeNN-QML). It contains fixed circuit checkpoints, their required classical feature encoders, evaluation records and a standalone inference script.

It is **not** a general-purpose language model, does not generate free text and is not directly compatible with the Hugging Face Transformers pipeline. The released text checkpoints classify English AG News topics and Banking77 banking intents. The Typed Decisions checkpoint handles a separate set of fixed question schemas.

> **Execution and evidence:** all reported circuit results were produced with Qiskit Aer simulation on classical CPU hardware. No physical QPU execution or quantum advantage is claimed.

## What is included

| Release | Task | Circuit widths | Files |
|---|---|---:|---|
| Typed Decisions 1.0.0 | 20 fixed question schemas | 6, 7 and 8 qubits | Fixed schema-specific gate parameters and replay artifacts |
| Text classification | AG News (4 classes) | 7 and 8 qubits | Circuit checkpoint plus TF-IDF/SVD encoder |
| Text classification | Banking77 (77 intents) | 7 and 8 qubits | Circuit checkpoint plus signed feature hashing |

The text classifiers are separate task-specific models. Do not mix a checkpoint and encoder from different runs or qubit widths.

## Text-classification results

Each sampled test column below contains 400 examples. The fresh sample is non-overlapping with the original sample.

### Seven-qubit results

| Task | Representation | Validation accuracy (ideal) | Original sample | Fresh sample |
|---|---|---:|---:|---:|
| AG News | TF-IDF + 127-component unsupervised SVD | 84.75% | 82.25% (329/400) | **85.75%** (343/400) |
| Banking77 | Revised signed feature hashing | 65.00% | 62.75% (251/400) | **64.25%** (257/400) |

### Eight-qubit results

| Task | Original sample | Fresh sample | Ideal remaining accuracy | Ideal full-test accuracy |
|---|---:|---:|---:|---:|
| AG News | 82.25% (329/400) | **84.25%** (337/400) | 86.5972% (7,200 examples) | 86.4605% |
| Banking77 | 69.25% (277/400) | **70.25%** (281/400) | 70.9701% (2,680 examples) | 70.8117% |

The eight-qubit Banking77 fresh-sample result is 6.00 percentage points above the seven-qubit result. AG News is 1.50 percentage points below its seven-qubit fresh-sample result. These are descriptive comparisons; paired statistical tests and multiple training seeds are still needed.

**This is not a qubit-only ablation.** The feature dimension also increases from 127 to 255. AG News uses a 129.8 MB unsupervised classical TF-IDF/SVD encoder. Banking77 uses signed feature hashing and no separate encoder file.

### Eight-qubit circuit resources

| Task | Checkpoint size | Encoder size | Circuit depth | CX gates | RY gates | RZ gates | Measurements |
|---|---:|---:|---:|---:|---:|---:|---:|
| AG News | 14,574 B | 129,841,284 B | 6,363 | 3,302 | 2,295 | 1,020 | 8 |
| Banking77 | 161,294 B | none | 113,308 | 58,928 | 39,525 | 19,635 | 8 |

The reported text evaluations use 4,096 terminal samples per decision. Raw and temperature-scaled ECE are different measures; temperature scaling adjusts confidence estimates, not the predicted class. Banking77's eight-qubit circuit is substantially deeper than AG News.

Detailed protocols and per-example results:
- [Seven-qubit experiment](https://github.com/vtavakkoli/QCeNN-QML/blob/main/laya-bench/TEXT.md)
- [Eight-qubit experiment](https://github.com/vtavakkoli/QCeNN-QML/blob/main/laya-bench/TEXT8.md)
- [Benchmark implementation](https://github.com/vtavakkoli/QCeNN-QML/tree/main/laya-bench)

## Install and use the Python Router

QCeNN-Laya provides a small Python API for the released text classifiers and the
separate Typed Decisions schemas. It downloads public checkpoints on first use
and caches them locally. No Hugging Face account or token is needed for this
public model.

### 1. Download the lightweight client

Python 3.12 or newer is recommended. The client files are small; the Router
downloads the selected checkpoint files automatically when first used.

~~~bash
python -m pip install huggingface_hub==0.36.0
~~~

~~~python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="vtava/QCeNN-Laya",
    repo_type="model",
    allow_patterns=[
        "README.md",
        "pyproject.toml",
        "requirements.txt",
        "predict_text.py",
        "qcenn_laya/*.py",
        "examples/router_quickstart.py",
    ],
    local_dir="qcenn-laya",
)
~~~

Install the pinned dependencies and the client:

~~~bash
cd qcenn-laya
python -m pip install -r requirements.txt
python -m pip install .
~~~

### 2. Classify text

~~~python
from qcenn_laya import Router

router = Router(qubits=8, shots=4096, seed=2026)

news = router.predict(
    "The government announced a new trade agreement.",
    task="ag",
)
print(news["answers"]["classification"]["label"])
# Business

banking = router.predict(
    "My card was swallowed by the ATM.",
    task="bank",
)
print(banking["answers"]["classification"]["label"])
# card_swallowed
~~~

The Banking77 class-name mapping is included in the release. Class ID 18 is
returned as the intent name card_swallowed; users do not need to provide a
separate labels JSON file.

### 3. Run multiple released text tasks for one message

The questions mapping names the output fields and selects one of the two fixed
text classifiers. It does not define new instructions or custom class criteria.

~~~python
message = "I was charged twice for March. Please refund the duplicate today."

result = router.predict(
    message,
    questions={
        "news_topic": "ag",
        "banking_intent": "bank",
    },
)

print(result["answers"]["news_topic"]["label"])
print(result["answers"]["banking_intent"]["label"])
print(result["routing"]["model"])
~~~

Each answer includes its class ID, label, sampled confidence, shot counts and
ideal class probabilities. Circuit depth and gate counts are returned under
result["resources"].

### 4. Laya-compatible choice / score / noul interface

The Router also accepts the familiar two-argument predict(state, questions)
shape for the released customer-service model:

~~~python
from qcenn_laya import Router

router = Router()  # downloads the public Typed Decisions checkpoint on first use

state = (
    "Hi, we were billed twice for March. Please refund the duplicate today "
    "or we will cancel our plan."
)
questions = {
    "department": {
        "type": "choice",
        "instructions": "Which department should handle this?",
        "criteria": {
            "billing": "invoices, payments, refunds",
            "technical": "bugs, outages, system errors",
            "other": "everything else",
        },
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgent is this?",
        "criteria": ["not urgent", "soon", "blocking"],
    },
    "churn_risk": {
        "type": "noul",
        "instructions": "Does the user threaten to cancel or leave?",
    },
}

result = router.predict(state, questions)
print(result["answers"]["department"]["choice"])
print(result["answers"]["churn_risk"]["noul"])
print(result["routing"]["model"])
~~~

This is an API compatibility adapter, not an arbitrary-question engine. It
routes to the already-trained customer_service checkpoints:
department uses the fixed category classifier, urgency uses the fixed
four-level urgency score, and churn_risk uses the fixed four-level risk
classifier. The supplied instructions are descriptive metadata and are not
interpreted by the circuit. Department criteria are used only to map the
trained labels (account, billing, delivery, refund, technical) to the caller's
output labels. Urgency criteria map the trained 0-3 score to the requested
ordinal labels.

**Interpretation of noul:** the current checkpoint does not contain a
separately trained binary cancellation head. For churn_risk, noul is the
sampled probability mass on trained risk levels 2 and 3:
P(churn_risk >= 2). It is a high-risk estimate, not a calibrated probability
that the customer literally will cancel. The result includes noul_definition
to make this distinction explicit.

Because the released customer-service model expects account metadata, a plain
string uses a documented baseline account profile. Supply actual metadata with
customer_context when available:

~~~python
result = router.predict(
    state,
    questions,
    customer_context={
        "tier": "premium",
        "prior_tickets_90d": 2,
        "tenure_months": 18,
        "lifetime_value_usd": 2500,
        "seats": 10,
    },
)
~~~

Run the complete example from the package directory:

~~~bash
python examples/laya_compatible_customer_service.py
~~~

### 4. Use the fixed Typed Decisions workflows

Typed Decisions is a separate structured-input model. It accepts a dictionary
matching the selected workflow's input schema and a list of supported question
names. The four workflows are agent_trace_observability, customer_service,
invoice_processing and security_incidents.

~~~python
customer_state = {
    "account": {
        "tier": "standard",
        "prior_tickets_90d": 2,
        "tenure_months": 18,
        "lifetime_value_usd": 1200,
        "seats": 5,
    },
    "thread": [
        {
            "role": "customer",
            "text": (
                "Hi, we were billed twice for March. Please refund the duplicate "
                "today or we will cancel our plan."
            ),
        }
    ],
}

decision = router.predict(
    customer_state,
    workflow="customer_service",
    questions=["category", "urgency", "churn_risk", "needs_human"],
)

print(decision["answers"]["category"]["choice"])       # e.g. "billing"
print(decision["answers"]["urgency"]["score"])       # ordinal score 0-3
print(decision["answers"]["needs_human"]["noul"])    # sampled P(true)
print(decision["routing"]["backend"])
~~~

Categorical questions expose a choice, numeric questions expose a score, and
binary questions expose a choice plus the sampled probability of true under
the noul field. For example, churn_risk is an ordinal 0-3 score in this
checkpoint, not a yes/no probability.

Question names must exist in the released schema. The Router does not interpret
arbitrary natural-language instructions, user-defined criteria or unseen
questions. Typed Decisions uses its released 4,096-shot evaluation protocol.

### 5. Eager loading and local checkpoints

By default, the Router downloads only the files needed for the requested task.
Use preload=True to download both text tasks and the Typed Decisions checkpoint
bundle during construction:

~~~python
router = Router(qubits=8, preload=True)
~~~

To use a previously downloaded text run instead of the Hub's current-run
pointer, pass model_dir="/path/to/text8-run" to Router. The directory must
contain the checkpoint and encoder files for the selected text task.

For offline Typed Decisions testing, pass typed_model_dir="/path/to/laya-v090".
That directory must contain predict.py, model.py, circuit.py, schemas.json and
verified/w{qubits}/models/soft.json. You can combine both local paths:

~~~python
router = Router(
    qubits=8,
    model_dir="/path/to/text8-run",
    typed_model_dir="/path/to/QCeNN-QML/laya-v090",
)
~~~

The command-line interface remains available:

~~~bash
python predict_text.py --task ag --qubits 8 \
  --model-dir /path/to/text8-run \
  --text "The government announced a new trade agreement."
~~~

All predictions use Qiskit Aer simulation on a classical CPU. The model does
not generate free text, and it does not execute on a physical quantum
processor. The text classifiers are English-only and task-specific.

See the [Router quick-start example](https://github.com/vtavakkoli/QCeNN-QML/blob/main/qcenn_laya_hf_update/examples/router_quickstart.py)
and the [source repository](https://github.com/vtavakkoli/QCeNN-QML).

## Architecture

The text-classification pipeline is hybrid:

1. **Classical text representation.** AG News uses TF-IDF followed by an unsupervised 255-component SVD encoder in the eight-qubit release. Banking77 uses signed word and character-trigram feature hashing.
2. **Classical state preparation.** The host normalizes and maps the feature vector into a 256-amplitude input state.
3. **Quantum decision circuit.** Fixed RY, RZ and controlled-X operations implement the learned transformation on eight simulated qubits.
4. **Measurement and decoding.** The simulator samples terminal measurements; the host aggregates counts into task classes.

There is no learned classical prediction head in the reported text-classification path. Text preprocessing, feature extraction, parameter fitting, state preparation, circuit construction and output decoding are classical. The quantum decision circuit is simulated by Qiskit Aer.

## Reproduce the experiments

To reproduce training and evaluation, use the public source repository:

[QCeNN-QML source code](https://github.com/vtavakkoli/QCeNN-QML)

The text benchmark downloads pinned public Parquet revisions from the dataset repositories and verifies their SHA-256 checksums. No private data, proprietary teacher weights or account credentials are required.

~~~bash
git clone https://github.com/vtavakkoli/QCeNN-QML.git
cd QCeNN-QML
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r laya-bench/requirements-text.txt

export LAYA_QUBITS=8
OUT="results/text8-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
python laya-bench/semantic.py "$OUT" --task ag
python laya-bench/semantic.py "$OUT" --task bank
cat "$OUT"/*-summary.json
~~~

On Windows PowerShell, set the width with `$env:LAYA_QUBITS = "8"` and use `python` to run the same Python scripts. Use a new output directory for each training run.

Dataset revisions:
- [AG News](https://huggingface.co/datasets/fancyzhx/ag_news), revision `eb185aade064a813bc0b7f42de02595523103ca4`.
- [Banking77](https://huggingface.co/datasets/PolyAI/banking77), revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`.
- [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions).

## Typed Decisions 1.0.0

The archived 1.0.0 configuration evaluates 2,000 synthetic Typed Decisions questions. The seven-qubit circuit answered **1,457 of 2,000** questions correctly in CPU simulation.

| Configuration | Accuracy | Match to Laya | Raw ECE | Mean CX gates |
|---|---:|---:|---:|---:|
| 6 qubits | 70.75% | 79.20% | 0.2743 | 722.3 |
| 7 qubits | **72.85%** | 79.75% | 0.3063 | 1,467.9 |
| 8 qubits | 72.75% | **80.00%** | 0.2994 | 2,959.1 |

The seven-qubit accuracy lead over eight qubits is only 0.10 percentage points and is not statistically resolved: the paired 95% case-bootstrap interval is −1.35 to +1.50 percentage points. Seven qubits use 50.4% fewer logical controlled-X gates. A classical ridge classifier using the same seven-qubit features scored 73.20%.

These models were trained using benchmark probabilities. The benchmark labels are model-generated and have been explored previously. Raw ECE uses 15 equal-width bins. No configuration met both earlier teacher-fidelity criteria.

For the Typed Decisions prediction interface and protocol, see the [Typed Decisions source guide](https://github.com/vtavakkoli/QCeNN-QML/tree/main/laya-v090).

## Limitations

- English-only text classification for the two released text tasks; no free-text generation.
- The classical feature encoder materially contributes to AG News performance.
- The seven- versus eight-qubit comparison changes both circuit width and feature dimension.
- Calibration remains imperfect, particularly before temperature scaling.
- Circuit depth and gate counts are logical simulator metrics, not physical hardware costs.
- No physical QPU execution, quantum advantage, general multilingual capability or superiority to classical baselines has been established.

## Attribution and licensing

QCeNN-QML — Vahid Tavakkoli (2026). See the [source repository](https://github.com/vtavakkoli/QCeNN-QML), [LICENSE](https://github.com/vtavakkoli/QCeNN-QML/blob/main/LICENSE), [NOTICE](https://github.com/vtavakkoli/QCeNN-QML/blob/main/NOTICE.md) and [CITATION.cff](https://github.com/vtavakkoli/QCeNN-QML/blob/main/CITATION.cff).

The QCeNN-QML software is distributed under the non-commercial terms in the repository license; commercial use requires a separate written license. Third-party datasets retain their own terms. In particular, consult the AG News and Banking77 dataset cards before redistributing dataset material. Original Laya model weights are not included.

The [Laya comparison package](https://pypi.org/project/laya/0.4.14/) provides external Jev and routed Laya reference figures only; those results use different systems and evaluation protocols.
