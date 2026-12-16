"""QCeNN-Laya V0.9. Only deterministic feature loading depends on the state.
The learned reflection vectors specify constant gates for a selected schema.
"""

import re, hashlib, os
import numpy as np
from scipy.fft import dct
from scipy.special import ndtr

W = int(os.environ.get("LAYA_QUBITS", "8"))
if W not in (6, 7, 8):
    raise ValueError("supported widths are 6, 7 and 8")
D = 2**W
S = 4096

WORKFLOWS = (
    "agent_trace_observability",
    "customer_service",
    "invoice_processing",
    "security_incidents",
)


def unit(x):
    return x / max(1e-14, np.linalg.norm(x))


def hashed(tokens, dim):
    z = np.zeros(dim)
    for t in tokens:
        j = int.from_bytes(
            hashlib.blake2b(t.encode(), digest_size=8).digest(), "little"
        )
        z[j % dim] += 1 if j >> 63 else -1
    return unit(z)


def flags(text, groups):
    return [int(bool(re.search(p, text))) for p in groups]


def indicator(s, options):
    return [float(s == t) for t in options.split()]


def numbers(v, limits):
    return [int(v >= t) for t in limits]


def features(s, workflow):
    # No fitted vocabulary or target fields. One input per case for all five questions.
    if workflow == WORKFLOWS[0]:
        a = s["trace_summary"]
        c = a["constraint_violations"]
        d = a["irreversible_actions"]
        e = a["tool_errors"]
        f = [c, d, e > 0, e > 1, e > 2, c * d, c * (e > 0), d * (e > 0)]
        f += indicator(s["agent"]["autonomy"], "unsupervised checkpointed dry_run")
        f += numbers(a["steps"], [5, 9, 12])
        f += flags(
            s["task"].lower(),
            [
                "delete",
                "migrate",
                "clean",
                "rotate",
                "update",
                "provision",
                "reconcile",
                "backfill",
                "triage",
                "report",
            ],
        )
        text = s["task"] + " " + " ".join(s["constraints"])
    elif workflow == WORKFLOWS[1]:
        a = s["account"]
        turns = s["thread"]
        user = " ".join(t["text"] for t in turns if t["role"] == "customer").lower()
        text = " ".join(t["text"] for t in turns).lower()
        f = indicator(a["tier"], "free standard premium enterprise")
        f += numbers(a["prior_tickets_90d"], [1, 3, 5]) + numbers(
            a["tenure_months"], [3, 12, 24]
        )
        f += numbers(a["lifetime_value_usd"], [500, 2000, 5000]) + numbers(
            a["seats"], [5, 20]
        )
        f += [turns[-1]["role"] == "customer", len(turns) > 2, len(turns) > 3]
        pats = [
            "refund|money back|reimburs",
            "credit|reverse",
            "cancel|terminat|clos(e|ing) my",
            "competitor|switch|elsewhere|another provider|leaving",
            "charg|bill|invoice|payment",
            "double|twice|duplicate",
            "ship|track|deliver|parcel|package|courier",
            "order|arriv|item",
            "plan|downgrade|upgrade|subscription",
            "password|sign.in|log.in|access|login",
            "account",
            "unable|cannot|can.t",
            "bug|crash|error|fail|broken|outage",
            "app |server|upload|software|connect|version",
            "work(ing)? again|resolved|all set|fixed|sorted|solved|no further",
            "thank|appreciate",
            "frustrat|annoy|upset|ridiculous|unacceptable|disappoint",
            "angry|fed up|furious|terrible|worst|outrage",
            "immediate|urgent|asap|today|deadline|right now",
            "still|again|repeated|already|multiple times",
            "escalat|supervisor|manager|human",
            "dispute|bank|legal|lawyer|chargeback",
            "last chance|if (you|this)|unless",
            "please|could you",
            "how (do|can)|where|when",
            "!",
            r"\?",
        ]
        f += (
            flags(user, pats)
            + flags(text, pats)
            + flags(turns[-1]["text"].lower(), pats)
        )
    elif workflow == WORKFLOWS[2]:
        i = s["invoice"]
        o = s["purchase_order"]
        d = s["delivery"]
        p = s["payment"]
        v = s["vendor_history"]
        x = sum(a["qty"] for a in i["lines"])
        y = sum(a["qty"] for a in o["lines"])
        z = d["received_qty"]
        dupe = i["id"] in v["prior_invoice_ids"]
        f = [dupe] * 6 + [
            i["currency"] == "USD",
            d["condition"] == "accepted",
            len(i["lines"]) != len(o["lines"]),
        ]
        for a, b in [
            (x, y),
            (x, z),
            (z, y),
            (i["total_usd"], o["total_usd"]),
            (i["total_usd"], sum(a["qty"] * a["unit_usd"] for a in i["lines"])),
            (i["total_usd"] / max(x, 1), o["total_usd"] / max(y, 1)),
        ]:
            if abs(a - b) < 0.005:
                a = b
            f += [a > b, a < b] + numbers(
                abs(a - b) / max(0.01, abs(b)), [0.001, 0.01, 0.05, 0.1, 0.25]
            )
        f += numbers(p["days_until_due"], [-10, -1, 0, 1, 5, 14])
        f += numbers(v["disputes_12m"], [1, 3, 5]) + numbers(
            i["total_usd"], [1000, 10000, 50000]
        )
        f += [p["discount_expires_in_days"] is not None, p["status"] == "overdue"]
        text = " ".join([i["currency"], p["terms"], d["condition"], p["status"]])
    else:
        a = s["alert"]
        c = s["context"]
        p = s["principal"]
        g = s["history"]
        f = indicator(
            a["rule"],
            "brute_force token_reuse mass_download dormant_account_use config_drift privilege_escalation impossible_travel malware_signature suspicious_process data_egress new_country_login disabled_logging",
        )
        f += indicator(c["asset_criticality"], "low medium high crown_jewel") * 2
        f += indicator(
            p["type"],
            "shared_mailbox service_account admin employee ci_runner contractor",
        )
        f += [
            p["mfa_enrolled"],
            c["source_on_allowlist"],
            c["change_window_active"],
            "secrets:read" in p["privileges"],
        ] * 2
        f += numbers(g["credential_rotation_days_ago"], [30, 90, 180, 365]) + numbers(
            g["prior_alerts_90d"], [1, 3, 8, 20]
        )
        f += numbers(g["distinct_countries_30d"], [2, 4, 8]) + numbers(
            g["logins_30d"], [1, 10, 100]
        )
        text = a["evidence"].lower()
        f += flags(
            text,
            [
                "unknown|unrecogn|unfamiliar",
                "approved|authori[sz]ed",
                "outside",
                "maintenance",
                "no mfa|without mfa",
                "privileged",
                "known|routine",
                "malicious|compromise",
                "blocked|prevented",
                "success",
                "suspicious",
                "sensitive|secret|production",
            ],
        )
    terms = re.findall("[a-z]+", text.lower())
    words = [t for t in terms if len(t) >= 3] + [
        a + " " + b for a, b in zip(terms, terms[1:])
    ]
    a = np.asarray(f, float)
    # Padding is reserved to complete an orthonormal measurement basis.
    return np.vstack(
        [
            np.pad(unit(a), (0, 248 - len(a))),
            np.pad(hashed(words, 248 - len(a)), (len(a), 0)),
        ]
    )


def encode(X, mix, scale):
    f = np.cos(mix) * X[:, 0] + np.sin(mix) * X[:, 1]
    if W < 8:
        # Assign input coordinates in order to the available feature slots.
        size = D - 8
        f = np.pad(f, ((0, 0), (0, (-248) % size))).reshape(len(f), -1, size).sum(1)
    f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-14)
    # Fixed orthonormal transform prevents sparse features from falling in a single output bin.
    f = dct(f, type=2, norm="ortho", axis=1)
    return np.column_stack(
        (np.full(len(f), np.sqrt(1 - scale**2)), scale * f, np.zeros((len(f), 7)))
    )


def reflectors(V):
    # Map each orthonormal learned row to its own basis state, preserving earlier rows.
    work = V.copy()
    result = []
    for j in range(len(V)):
        u = work[j].copy()
        u[j] += 1 if u[j] >= 0 else -1
        u = unit(u)
        work -= 2 * np.outer(work @ u, u)
        result.append(u)
    assert np.max(np.abs(abs(work) - np.eye(len(V), D))) < 1e-9
    return np.stack(result)


def apply(X, R):
    z = X.copy()
    for u in R:
        z -= 2 * np.outer(z @ u, u)
    return z


def distribution(z, k):
    return np.column_stack([(z[:, j::k] ** 2).sum(1) for j in range(k)])


def fit_basis(train, targets, x, scale, penalty, exponent):
    # Offline fit only. Solve centered multi-output ridge in amplitude coordinates.
    k = targets.shape[1]
    y = targets - targets.mean(1, keepdims=True)
    f = train[:, 1 : D - 7] / scale
    A = f - f.mean(0)
    B = A.T @ np.linalg.solve(A @ A.T + penalty * np.eye(len(A)), y - y.mean(0))
    c = y.mean(0) - f.mean(0) @ B
    U, s, V = np.linalg.svd(B, full_matrices=False)
    gain = max(s[0], 1e-9)
    weights = (V.T * ((s / gain) ** exponent)) @ U.T
    # Signal rows plus a shared reference. The blank coordinates complete the row Gram matrix.
    v = unit(np.ones(k) / np.sqrt(k) + scale * c / (gain * np.sqrt(1 - scale**2)))
    P = np.eye(k) - np.outer(v, v)
    weights = P @ weights
    eig, Q = np.linalg.eigh(P - weights @ weights.T)
    comp = (Q * np.sqrt(np.maximum(eig, 0))) @ Q.T
    rows = np.column_stack([v, weights, comp, np.zeros((k, 7 - k))])
    assert np.max(np.abs(rows @ rows.T - np.eye(k))) < 1e-9
    R = reflectors(rows)
    # Same-feature linear comparator.
    linear = x[:, 1 : D - 7] @ B / scale + c
    return R, linear


def predict(X, model):
    r = np.asarray(model["reflections"])
    data = encode(X, model["mix"], model["scale"])
    return distribution(apply(data, r), len(r))


def score_selection(t, p):
    # Approximate probability of the reference mode beating its strongest rival at S shots.
    i = t.argmax(1)
    a = p[np.arange(len(t)), i]
    b = np.max(p - np.eye(p.shape[1])[i], axis=1)
    variance = (a + b - (a - b) ** 2).clip(1e-12)
    miss = ndtr((b - a) * np.sqrt(S / variance)).mean()
    return float(miss - 0.25 * (t * np.log(p.clip(1e-12))).sum(1).mean())


def select(X, t, n):
    # All selection is restricted to training and validation.
    k = t.shape[1]
    val = t[n:]
    options = []
    for mix in (0.0, 0.35, 0.85):
        for scale in (0.35, 0.60, 0.78):
            x = encode(X, mix, scale)
            for penalty in (0.01, 0.1, 1, 3):
                for exponent in (1.0, 0.55):
                    R, L = fit_basis(x[:n], t[:n], x[n:], scale, penalty, exponent)
                    p = distribution(apply(x[n:], R), k)
                    loss = score_selection(val, p)
                    options.append(
                        (
                            loss,
                            dict(
                                mix=mix,
                                scale=scale,
                                penalty=penalty,
                                exponent=exponent,
                                reflections=R.tolist(),
                                validation_loss=float(loss),
                            ),
                        )
                    )
    return min(options, key=lambda item: item[0])[1]


def objective(vec, X, t, base, reg):
    raw = vec.reshape(base.shape)
    norm = np.linalg.norm(raw, axis=1, keepdims=True)
    U = raw / norm
    z = X.copy()
    inputs = []
    for u in U:
        inputs.append(z)
        z = z - 2 * np.outer(z @ u, u)
    p = distribution(z, len(U)) + 1e-14
    loss = -(t * np.log(p)).sum() / len(X) + 0.5 * reg * np.sum((U - base) ** 2)
    g = (-2 / len(X)) * z * (t / p)[:, np.arange(D) % len(U)]
    grad = np.empty_like(U)
    for j in reversed(range(len(U))):
        x, u = inputs[j], U[j]
        grad[j] = -2 * ((x @ u) @ g + (g @ u) @ x) + reg * (u - base[j])
        g = g - 2 * np.outer(g @ u, u)
    grad = (grad - U * (grad * U).sum(1, keepdims=True)) / norm
    return loss, grad.ravel()


def refine(train, val, t, n, model):
    from scipy.optimize import minimize

    base = np.array(model["reflections"])
    original = float(model["validation_loss"])
    best = dict(model, regularizer=None, step=0, initial_loss=original)
    for reg in (0.05, 0.005):
        steps = []

        def record(vec):
            steps.append(vec.copy())

        minimize(
            objective,
            base.ravel(),
            args=(train, t[:n], base, reg),
            jac=True,
            method="L-BFGS-B",
            callback=record,
            options=dict(maxiter=45),
        )
        for i, v in enumerate(steps, 1):
            if i not in (2, 5, 10, 20, 30, 45) and i != len(steps):
                continue
            R = v.reshape(base.shape)
            R = R / np.linalg.norm(R, axis=1, keepdims=True)
            probs = distribution(apply(val, R), len(R))
            score = score_selection(t[n:], probs)
            if score < best["validation_loss"]:
                best.update(
                    regularizer=reg,
                    step=i,
                    reflections=R.tolist(),
                    validation_loss=score,
                )
    return best
