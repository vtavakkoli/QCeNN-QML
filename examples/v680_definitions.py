"""Small fit check for a shared prompt format and eight known definitions.

Run with Python and redirect stdout to a JSONL file. The held-out prompts
reuse training facts. This measures recall under rewording only.
"""
import json

DEFINITIONS = {
    "a qubit": "A qubit can be in a superposition of zero and one.",
    "a bit": "A bit stores either zero or one.",
    "a photon": "A photon is a particle of light.",
    "an electron": "An electron is a particle with a negative electric charge.",
    "a proton": "A proton is a particle with a positive electric charge.",
    "a neutron": "A neutron is a particle with no electric charge.",
    "an atom": "An atom has a nucleus surrounded by electrons.",
    "a molecule": "A molecule consists of atoms bonded together.",
}

PROMPTS = (
    "What is {}?",
    "Can you describe {}?",
    "In simple words, what is {}?",
    "Briefly explain {}.",
    "Explain {} in simple words.",
    "What do you mean by {}?",
    "Give me a definition of {}.",
    "In one sentence, define {}.",
    "How would you describe {}?",
    "What exactly is {}?",
    "Please explain {} briefly.",
    "Tell me about {}.",
    "Can you define {} in one sentence?",
    "Give a short description of {}.",
    "Describe {} in plain language.",
    "Explain {} briefly.",
)


if __name__ == "__main__":
    for topic, response in DEFINITIONS.items():
        for template in PROMPTS:
            print(json.dumps({"instruction": template.format(topic), "response": response}))
