"""Small English sentence corpus. The generator is used for training and evaluation only."""
import random

ANIMALS = {
    "cat": ("sleeping", "on the sofa"),
    "dog": ("playing", "in the garden"),
    "rabbit": ("hiding", "in the grass"),
    "bird": ("singing", "in the tree"),
    "horse": ("running", "across the field"),
    "fox": ("walking", "through the forest"),
    "bear": ("resting", "under a tree"),
    "duck": ("swimming", "in the pond"),
    "mouse": ("looking", "for some food"),
    "tiger": ("moving", "through the grass"),
    "goat": ("standing", "on a rock"),
    "lion": ("sleeping", "in the sun"),
}
ADJECTIVES = "small young happy sleepy quiet little hungry playful tired friendly curious gentle".split()
PLACES = "river lake house bridge road tree pond forest school garden farm hill".split()
STEMS = [
    "Write a short sentence about {x}.", "Describe {x} in one sentence.",
    "Tell me about {x}.", "Make a sentence about {x}.",
    "Write about {x}.", "Give me a sentence about {x}.",
    "Please describe {x}.", "Say something about {x}.",
    "Write one sentence about {x}.", "Can you describe {x}?",
    "Make up a short sentence about {x}.", "Tell me something about {x}.",
]
FACTS = {
    "artificial intelligence": "Artificial intelligence lets computers learn from data and solve problems.",
    "a photon": "A photon is a particle of light.",
    "quantum computing": "Quantum computers use qubits to process information.",
    "a qubit": "A qubit is a unit of quantum information.",
    "a robot": "A robot is a machine that can perform tasks.",
    "a digital twin": "A digital twin represents a real system in a computer.",
    "a planet": "A planet travels around a star.",
    "the moon": "The moon reflects light from the sun.",
    "the sun": "The sun is the closest star to Earth.",
    "gravity": "Gravity pulls objects toward each other.",
    "an electron": "An electron has a negative electric charge.",
    "a proton": "A proton has a positive electric charge.",
    "a neutron": "A neutron has no net electric charge.",
    "a telescope": "A telescope collects light from distant objects.",
    "a rainbow": "A rainbow appears when water drops split sunlight into colors.",
    "a computer": "A computer follows instructions to process data.",
    "a rainy day": "Rain taps on the window. Children jump in puddles.",
    "a sunny day": "The sun shines brightly. Children play in the park.",
    "a snowy day": "Snow covers the ground. Children build a snowman.",
    "a windy day": "The wind shakes the trees. Leaves fly across the road.",
}
COUNTRIES = {"Austria":"Vienna", "France":"Paris", "Italy":"Rome", "Spain":"Madrid",
             "Germany":"Berlin", "Japan":"Tokyo", "England":"London", "Portugal":"Lisbon"}
EXPLANATIONS = {
    "plants need sunlight": "Plants use sunlight to make food.",
    "water freezes": "Water freezes when it gets cold enough to form ice.",
    "birds fly": "Birds use their wings to create lift.",
    "we need sleep": "Sleep helps the body and brain recover.",
    "ice melts": "Ice melts when it absorbs enough heat.",
}


def corpus(seed=860):
    """Hold out attribute/animal and place/animal combinations across all prompts."""
    rng = random.Random(seed)
    rows = []
    def add(part, task, prompt, answer):
        rows.append(dict(split=part, task=task, prompt=prompt, answer=answer))
    def phrasings(task, prompts, answer):
        for i, prompt in enumerate(prompts):
            part = "test" if i == len(prompts)-1 else "validation" if i == len(prompts)-2 else "train"
            add(part, task, prompt, answer)

    for i, (animal, (verb, where)) in enumerate(ANIMALS.items()):
        phrasings("animal", [s.format(x="a "+animal) for s in STEMS],
                  f"The {animal} is {verb} {where}.")
        for task, values in [("attribute", ADJECTIVES), ("place", PLACES)]:
            for j, value in enumerate(values):
                # Each animal has one validation and two test combinations per task.
                index = (j - 5*i) % len(values)
                part = "test" if index in (0, 3) else "validation" if index == 1 else "train"
                if task == "attribute":
                    subject = f"a {value} {animal}"
                    answer = f"The {value} {animal} is {verb} {where}."
                else:
                    subject = f"a {animal} near a {value}"
                    answer = f"The {animal} is {verb} near the {value}."
                for template in (rng.sample(STEMS[:10], 4) if part=="train" else [STEMS[(i+j)%10]]):
                    add(part, task, template.format(x=subject), answer)
                if part=="test":
                    add("transfer", task, f"Could you compose a line about {subject}?", answer)

    for topic, answer in FACTS.items():
        patterns = [
            "What is {x}?", "Explain {x} in simple words.", "Tell me about {x}.",
            "Describe {x}.", "Explain {x}.", "What do you know about {x}?",
            "Tell me something about {x}.", "Give me a simple explanation of {x}.",
            "Write about {x}.", "Please explain {x}.", "Can you explain {x}?",
            "How would you describe {x}?", "Please tell me about {x}.",
            "Could you explain {x} to me?",
        ]
        if topic.endswith(" day"):
            patterns.insert(0,"Write two sentences about {x}.")
        phrasings("topic",[s.format(x=topic) for s in patterns],answer)

    for country, capital in COUNTRIES.items():
        phrasings("capital",[s.format(x=country) for s in [
            "What is the capital of {x}?", "Name the capital of {x}.", "What is the capital city of {x}?",
            "Tell me the capital of {x}.", "Which city is the capital of {x}?", "Capital of {x}?",
            "Can you name the capital of {x}?", "Which city serves as the capital of {x}?",
            "Do you know the capital of {x}?", "What city is the capital of {x}?",
        ]], f"The capital of {country} is {capital}.")
    for topic,answer in EXPLANATIONS.items():
        first, rest = topic.split(" ",1)
        verb = "do" if first in ("plants","birds","we") else "does"
        rest = rest[:-1] if verb=="does" else rest
        question = f"{verb} {first} {rest}"
        prompts = [s.format(x=topic) for s in [
            "Explain why {x}.", "Tell me why {x}.", "Please explain why {x}.",
            "Can you tell me why {x}?", "I wonder why {x}.",
            "Give a reason why {x}.","Can you explain why {x}?",
        ]]
        prompts[:0] = ["Why "+question+"?", "Why exactly "+question+"?"]
        phrasings("why",prompts,answer)
    rng.shuffle(rows)
    keys = [" ".join(r["prompt"].casefold().split()) for r in rows]
    if len(set(keys)) != len(rows):
        raise ValueError("Duplicate prompt")
    train = {r["answer"] for r in rows if r["split"]=="train"}
    if any(r["answer"] in train for r in rows if r["split"]!="train" and r["task"] in ("attribute","place")):
        raise ValueError("Held-out sentence in training")
    return rows
