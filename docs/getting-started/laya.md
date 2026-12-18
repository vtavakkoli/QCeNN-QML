# QCeNN-Laya on a CPU

Use Python 3.12 from the repository root. The [Router](../../qcenn_laya_hf_update) and the [archived CLI](../../packages/qcenn-laya) both install `qcenn_laya`. Give each a separate environment. The main research package has its own optional training dependencies.

```bash
python3.12 -m venv .venv-router
source .venv-router/bin/activate
python -m pip install ./qcenn_laya_hf_update
```

## Try a local customer-service decision

Save the following code as a Python file and run it from the checkout root, or paste it into a Python session. It reads the checked-in [Typed Decisions bundle](../../laya-v090). It needs no Hub login or model download.

```python
from qcenn_laya import Router

router = Router(qubits=8, typed_model_dir="laya-v090")
message = "Hi, we were billed twice for March. Please refund the duplicate today or we will cancel our plan."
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
result = router.predict(message, questions)
answers = result["answers"]
print(answers["department"]["choice"], answers["urgency"]["label"])
print(answers["churn_risk"]["noul"], result["routing"]["backend"])
```

The Router maps department to the trained category, groups urgency into three buckets and reports the share of shots giving churn risk of at least two on its ordinal scale. That share cannot estimate the probability of actual cancellation. The adapter uses fixed field mappings and default account features. See the [complete example](../../qcenn_laya_hf_update/examples/laya_compatible_customer_service.py) for account overrides and the [schema list](../../laya-v090/schemas.json) for supported fields.

## Classify English text

The two text classifiers use separate checkpoints. The following example resolves the current eight-qubit run on [Hugging Face](https://huggingface.co/vtava/QCeNN-Laya) on first use. Pin `revision` to a trusted Hub commit for repeatable runs.

```python
from qcenn_laya import Router

router = Router(qubits=8)
for task, text in [
    ("ag", "The government announced a new trade agreement."),
    ("bank", "My card was swallowed by the ATM."),
]:
    answer = router.predict(text, task=task)["answers"]["classification"]
    print(task, answer["label"], answer["sampled_confidence"])
```

For local inference set `model_dir` to a run containing `ag.npz`, `ag-encoder.npz` and `bank-hash.npz`. The sampled fraction is a raw measurement statistic. Compare [seven-qubit training](../../laya-bench/TEXT.md) and [eight-qubit training](../../laya-bench/TEXT8.md) for calibration, encoder cost and sample definitions.

## Check the archived measurements

```bash
(cd laya-v090 && sha256sum --quiet -c SHA256SUMS)
python laya-v090/dashboard.py laya-v090/verified results/laya-report
diff -r laya-v090/reference results/laya-report
```

This regenerates the HTML and CSV from saved counts. A [full replay](../../laya-v090/README.md) also fits and simulates the models. The [visibility study](../benchmarks/laya-visibility.md) and [structured pilot](../benchmarks/laya-v0.8.md) use separate protocols.
