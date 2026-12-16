"""QCeNN-Laya Router quick start.

From the downloaded Hugging Face model repository:
    python -m pip install -r requirements.txt
    python -m pip install .
"""

from qcenn_laya import Router


router = Router(qubits=8, shots=4096, seed=2026)

# 1. English topic classification (AG News: four classes).
news = router.predict(
    "The government announced a new trade agreement.",
    task="ag",
)
print("AG News:", news["answers"]["classification"]["label"])
print("Model:", news["routing"]["model"])

# 2. Fine-grained banking intent classification (Banking77: 77 classes).
banking = router.predict(
    "My card was swallowed by the ATM.",
    task="bank",
)
print("Banking77:", banking["answers"]["classification"]["label"])

# 3. Run two released text tasks for the same message in one call.
message = "I was charged twice for March. Please refund the duplicate today."
both = router.predict(
    message,
    questions={
        "news_topic": "ag",
        "banking_intent": "bank",
    },
)
for name, answer in both["answers"].items():
    print(f"{name}: {answer['label']} ({answer['sampled_confidence']:.3f})")

# 4. Structured Typed Decisions use a structured state and fixed schema names.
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
print("Category:", decision["answers"]["category"]["choice"])
print("Urgency:", decision["answers"]["urgency"]["score"])
print("Churn risk:", decision["answers"]["churn_risk"]["score"])
print("Needs human (P[true]):", decision["answers"]["needs_human"]["noul"])

# The Router downloads public checkpoints on first use and caches them.
# Router(preload=True) downloads the available checkpoint bundles up front.
