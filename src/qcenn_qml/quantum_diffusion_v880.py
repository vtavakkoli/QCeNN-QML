"""V8.8 bounded, contrastive masked diffusion reranker.

Proposals remain arbitrary text. All conversion between the two native
tokenizers takes place via the original strings. No cross-vocabulary ID map.
"""
import math
import torch

VERSION = "qcenn-v8.8.0"
DEFAULT_WEIGHT = .10
SMOOTH = .01


def combine(reference, conditional, neutral, weight=DEFAULT_WEIGHT, *, center=False):
    """Log-likelihood correction bounded by weight nats in either direction."""
    if not 0 <= weight <= 1:
        raise ValueError("Invalid quantum weight")
    if not reference or not len(reference) == len(conditional) == len(neutral):
        raise ValueError("Misaligned candidate scores")
    if not all(math.isfinite(x) for scores in (reference, conditional, neutral) for x in scores):
        raise ValueError("Non-finite score")
    lifts = [a-b for a,b in zip(conditional, neutral)]
    offset = math.fsum(lifts)/len(lifts) if center else 0.
    return [q + weight * math.tanh(2 * (lift-offset))
            for q, lift in zip(reference, lifts)]


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def windows(prefix, tokens, block, budget):
    """Mask one token at a time, carrying all completed blocks as history."""
    if not tokens or budget < 1:
        raise ValueError("Nonempty answer and positive position budget required")
    n = min(len(tokens), budget)
    for i in range(n):
        pos = (2*i+1)*len(tokens)//(2*n)
        start = pos//block*block
        segment = tokens[start:start+block]
        visible = segment + [-1]*(block-len(segment))
        slot = pos-start
        visible[slot] = -1
        yield (prefix+tokens[:start] or [-1], visible, slot, tokens[pos])


def analytic(model, x, y, slots, targets):
    """Probability that each of four measured output nibbles matches the target."""
    mass, bank, routes = model(x, y)
    ix = torch.arange(len(x), device=x.device)
    mass, bank = mass[ix, slots], bank[ix, slots]
    digits = (targets[:, None] >> torch.arange(12, -1, -4, device=x.device)) & 15
    values = bank.gather(-1, digits[:, :, None, None].expand(-1, -1, 2, 1)).squeeze(-1)
    paths = torch.stack([values[:, j].index_select(-1, routes[:, j]) for j in range(4)], -1)
    matches = (mass[:, :, None] * paths).sum(1)
    joint = (mass * paths.prod(-1)).sum(1)
    return matches, joint


def measured(model, x, y, slots, targets, shots, seed, threads):
    """Read all 16 output wires in Aer. No direct use of teacher probabilities."""
    if shots < 1:
        raise ValueError("Provide positive shots")
    circuits = [model.circuit(x[j:j+1], y[j:j+1], slot) for j, slot in enumerate(slots.tolist())]
    result = model.simulator(threads).run(model.compile(circuits), shots=shots,
                                          seed_simulator=seed).result()
    rows = []
    for j, target in enumerate(targets.tolist()):
        counts = result.get_counts(j).int_outcomes()
        if sum(counts.values()) != shots or max(counts) >= model.vocab:
            raise RuntimeError("Bad Aer measurement")
        rows.append([sum(n for v, n in counts.items() if ((v ^ target) >> shift) & 15 == 0)/shots
                     for shift in (12, 8, 4, 0)])
    return model.word.new_tensor(rows), None


class Reranker:
    def __init__(self, model, tokenizer, budget=8, weight=DEFAULT_WEIGHT):
        if model.mode != "quantum":
            raise ValueError("The V8.8 scorer expects a quantum V8.7 checkpoint")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.budget = budget
        self.weight = weight

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    @torch.inference_mode()
    def evidence(self, prompt, choices, *, engine="mode", shots=256, seed=12345, threads=1):
        if engine not in ("mode", "aer"):
            raise ValueError("Unknown evidence engine")
        device = self.model.word.device
        prefix = self.ids(prompt)
        queries, lengths, token_counts = [], [], []
        for option in choices:
            tokens = self.ids(option)
            blocks = list(windows(prefix, tokens, self.model.block, self.budget))
            queries.extend(blocks)
            lengths.append(len(blocks))
            token_counts.append(len(tokens))
        scores, joints = [], []
        batch = 8 if engine == "aer" else 64
        for offset in range(0, len(queries), batch):
            prompts, visible, slots, targets = zip(*queries[offset:offset+batch])
            width = max(map(len, prompts))
            x = torch.tensor([p+[-1]*(width-len(p)) for p in prompts], device=device)
            y, s, t = [torch.tensor(z, device=device) for z in (visible, slots, targets)]
            if engine == "aer":
                p, joint = measured(self.model, x, y, s, t, shots, seed+offset, threads)
            else:
                p, joint = analytic(self.model, x, y, s, t)
                joints.append(joint.clamp_min(1e-30).log())
            # Smooth each four-bit event towards uniform over the allowed digits.
            base = p.new_tensor([1/12, 1/16, 1/16, 1/16])
            scores.append(((1-SMOOTH)*p+SMOOTH*base).log().mean(1))

        def average(parts):
            return [float(v.mean()) for v in torch.cat(parts).split(lengths)]
        return dict(nibble=average(scores), joint=average(joints) if joints else None,
                    masked=lengths, tokens=token_counts)

    def rank(self, prompt, choices, reference, wrong_question=None, **options):
        cond = self.evidence(prompt, choices, **options)
        blind = self.evidence("", choices, **options)
        hybrid = combine(reference, cond["nibble"], blind["nibble"], self.weight)
        scores = dict(qwen=reference, hybrid=hybrid, quantum_only=cond["nibble"],
                      blind=blind["nibble"])
        # Exploratory diagnostic. Long question prefixes can saturate tanh
        # on every candidate. Remove the common shift before bounding the lift.
        scores["centered"] = combine(reference, cond["nibble"], blind["nibble"],
                                     self.weight, center=True)
        if cond["joint"] is not None:
            scores["v870_joint"] = cond["joint"]
        if wrong_question is not None:
            wrong = self.evidence(wrong_question, choices, **options)
            scores["shuffled_quantum"] = wrong["nibble"]
            scores["hybrid_shuffled_quantum"] = combine(reference, wrong["nibble"],
                                                         blind["nibble"], self.weight)
            scores["centered_shuffled_quantum"] = combine(reference, wrong["nibble"],
                                                            blind["nibble"], self.weight, center=True)
        return dict(scores=scores, predictions={name:argmax(v) for name,v in scores.items()},
                    masked=cond["masked"], tokens=cond["tokens"],
                    circuits=2*sum(cond["masked"]) if options.get("engine")=="aer" else 0)
