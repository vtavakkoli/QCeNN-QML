"""Laya V0.8 input features. Only the state and the individual question enter the encoder."""

import hashlib
import math
import re
from collections import Counter
from types import SimpleNamespace

import numpy as np

from .laya_encoding import canonical, encode

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def words(value):
    return re.findall(r"[^\W_]+", str(value).casefold())


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1.0e-12)


def hashed(features, size):
    out = np.zeros(size, dtype=np.float32)
    for key, weight in features.items():
        h = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8, person=b"Laya08").digest(), "little")
        out[h % size] += weight if h >> 63 else -weight
    return unit(out)


def numeric(values, key, v):
    if not math.isfinite(v):
        raise ValueError("Nonfinite numeric field")
    sign = int(v > 0) - int(v < 0)
    values[key + ":sign=" + str(sign)] += 1
    values[key + ":log"] += math.copysign(math.log1p(abs(v)), v) / 5
    values[key + ":bin=" + str(math.floor(math.log2(1 + abs(v))))] += 1


def invoice_relations(s):
    """Compare aggregates without assuming a one-to-one line ordering or matching SKUs."""
    inv, order = s["invoice"], s["purchase_order"]
    il, ol = inv["lines"], order["lines"]
    fields = Counter()

    def compare(key, x, y, tolerance=0.005):
        delta = x - y
        if abs(delta) < tolerance:
            delta = 0.0
        numeric(fields, key, delta)
        fraction = delta / max(abs(y), 0.01)
        fields[key + ":relative"] = math.tanh(fraction * 5)
        for t in (0.001, 0.01, 0.05, 0.1, 0.25):
            fields[f"{key}:abs_gt_{t}"] = float(abs(fraction) > t)

    iq, oq = (sum(line["qty"] for line in lines) for lines in (il, ol))
    received = s["delivery"]["received_qty"]
    compare("billed_ordered", iq, oq)
    compare("billed_received", iq, received)
    compare("received_ordered", received, oq)
    compare("line_count", len(il), len(ol))
    fields["duplicate_id"] = float(inv["id"] in s["vendor_history"]["prior_invoice_ids"])
    fields["extra_line"] = float(len(il) > len(ol))
    fields["past_due"] = float(s["payment"]["days_until_due"] < 0)
    if inv["currency"] == "USD":
        compare("total", inv["total_usd"], order["total_usd"])
        compare("invoice_sum", inv["total_usd"], sum(line["total_usd"] for line in il))
        compare("line_math", inv["total_usd"], sum(line["qty"] * line["unit_usd"] for line in il))
        if iq and oq:
            compare("effective_price", inv["total_usd"] / iq, order["total_usd"] / oq)
        if len(il) == len(ol) == 1:
            compare("unit_price", il[0]["unit_usd"], ol[0]["unit_usd"])
    return fields


def structured(state, question, workflow):
    paths, crosses, quantities = Counter(), Counter(), Counter()
    qwords = set(words(canonical(question)))
    prompt = " ".join(words(question.get("instructions", "")))
    criteria = question.get("criteria", {})
    if isinstance(criteria, list):
        criteria = dict(enumerate(criteria))
    criteria = {str(k): set(words(str(k) + " " + str(v))) for k, v in criteria.items()}
    content = Counter()

    def walk(path, value):
        if isinstance(value, dict):
            for name in sorted(value):
                walk(path + "." + name, value[name])
        elif isinstance(value, list):
            numeric(quantities, path + ":length", len(value))
            for idx, item in enumerate(value):
                role = item.get("role", "") if isinstance(item, dict) else ""
                walk(path + "[]" + str(role), item)
                if role and idx == len(value) - 1:
                    paths["last_speaker=" + str(role)] += 2
                    for token in words(item.get("text", "")):
                        paths["last_turn=" + token] += 0.75
        elif isinstance(value, bool) or value is None:
            paths[path + "=" + str(value)] += 2
        elif isinstance(value, (int, float)):
            numeric(quantities, path, value)
        else:
            tokens = words(value)
            if len(tokens) <= 5:
                paths[path + "=" + str(value).casefold()] += 1.5
            for i, t in enumerate(tokens):
                content[t] += 1
                paths[path + ":" + t] += 1
                if i:
                    paths[path + ":" + tokens[i - 1] + " " + t] += 0.6
                if t in qwords:
                    crosses["match:" + path + ":" + t] += 2
                crosses[prompt + "|" + path + ":" + t] += 0.35

    walk("state", state)
    for label, tokens in criteria.items():
        overlap = set(content) & tokens
        crosses["overlap:" + label] += len(overlap) / math.sqrt(max(1, len(tokens)))
        for t in sorted(overlap):
            crosses["criterion:" + label + ":" + t] += 1
    if workflow == "invoice_processing":
        quantities.update({"invoice:" + k: 2 * v for k, v in invoice_relations(state).items()})
    return hashed(paths, 1024), hashed(crosses, 512), hashed(quantities, 256)


def encode_one(job):
    workflow, state, question, encoding, largest = job
    cfg = SimpleNamespace(**encoding)
    old = encode(state, question, cfg)[1]
    cfg.features = largest
    lexical = encode(state, question, cfg)[1]
    return old, np.concatenate((lexical, *structured(state, question, workflow)))


def views(packed, sizes):
    """Power-of-two folding preserves the signed lexical hash across resolutions."""
    d = max(sizes)
    lex, paths, crosses, numbers = np.split(packed, [d, d + 1024, d + 1536], axis=1)

    def normalized(x):
        return x / np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True))

    yield "wide", lex
    yield "paths", normalized(np.hstack((lex, paths)))
    yield "question", normalized(np.hstack((lex, paths, crosses)))
    for size in sizes:
        folded = normalized(lex.reshape(len(lex), -1, size).sum(1))
        yield f"full_{size}", normalized(np.hstack((folded, paths, crosses, numbers)))


def semantic(texts, snapshot, device, batch=32):
    """Frozen MiniLM, mean-pool every non-padding token across all chunks."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = (
        AutoModel.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True
        )
        .to(device)
        .eval()
    )
    result = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch):
            block = texts[start : start + batch]
            tokens = tok(
                block,
                truncation=True,
                max_length=256,
                return_overflowing_tokens=True,
                padding=True,
                return_tensors="pt",
            )
            owner = tokens.pop("overflow_to_sample_mapping")
            vectors = torch.zeros(len(block), model.config.hidden_size, dtype=torch.float64)
            for i in range(0, len(owner), batch):
                inputs = {k: v[i : i + batch].to(device) for k, v in tokens.items()}
                h = model(**inputs).last_hidden_state
                pooled = (h * inputs["attention_mask"].unsqueeze(-1)).sum(1)
                vectors.index_add_(0, owner[i : i + batch], pooled.double().cpu())
            result.append(torch.nn.functional.normalize(vectors).float().numpy())
    return np.concatenate(result)
