"""Laya-compatible QCeNN-Laya customer-service example.

The call shape mirrors the Laya Router API. QCeNN-Laya maps these three
questions to its released customer_service checkpoints:
  department -> category (choice)
  urgency -> urgency (ordinal score)
  churn_risk -> churn_risk (ordinal risk, exposed as P(score >= 2))

Install the package from qcenn_laya_hf_update before running:
    python -m pip install -r requirements.txt
    python -m pip install .
"""

from qcenn_laya import Router


router = Router()  # lazily downloads the public Typed Decisions checkpoint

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

print("Department:", result["answers"]["department"]["choice"])
print("Urgency:", result["answers"]["urgency"]["label"])
print("Urgency score:", result["answers"]["urgency"]["score"])
print("Churn risk:", result["answers"]["churn_risk"]["noul"])
print("Churn risk basis:", result["answers"]["churn_risk"]["noul_definition"])
print("Model:", result["routing"]["model"])
print("Backend:", result["routing"]["backend"])

# Optional: provide real account metadata instead of the documented baseline.
# result = router.predict(
#     state,
#     questions,
#     customer_context={
#         "tier": "premium",
#         "prior_tickets_90d": 2,
#         "tenure_months": 18,
#         "lifetime_value_usd": 2500,
#         "seats": 10,
#     },
# )
