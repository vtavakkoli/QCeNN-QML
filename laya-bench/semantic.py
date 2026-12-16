"""Width-configurable 7q/8q text classifier with an unsupervised encoder."""

from bench import (
    np,
    random,
    Path,
    W,
    D,
    apply,
    reflectors,
    distribution,
    temperature,
    score,
    save,
    batch,
)
from data import datasets
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


def split(src):
    train, test = src
    rng = random.Random(411)
    rng.shuffle(train)
    ids = rng.sample(range(len(test)), 400)
    return train[400:], train[:400], ids


def transform(A, sv, power, mu, scale):
    x = normalize((A - mu) / sv**power)
    return np.column_stack([np.full(len(x), np.sqrt(1 - scale**2)), scale * x])


def basis(x, y, k, reg):
    v = np.ones(k) / np.sqrt(k)
    b = np.linalg.solve(x.T @ x + reg * np.eye(x.shape[1]), x.T @ np.eye(k)[y])
    u, s, w = np.linalg.svd((np.eye(k) - np.outer(v, v)) @ b.T, full_matrices=False)
    mat = u[:, :-1] @ w[:-1]
    return reflectors(np.column_stack([v, mat]))


def train(task, fit, cal, out):
    k = 4 if task == "ag" else 77
    text, y = zip(*fit)
    y = np.array(y)
    assert len(set(y)) == k
    val, b = zip(*cal)
    b = np.array(b)
    tf = TfidfVectorizer(
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=3 if task == "ag" else 2,
        max_features=60000,
        stop_words="english" if task == "ag" else None,
    )
    mat = tf.fit_transform(text)
    svd = TruncatedSVD(n_components=D - 1, n_iter=5, random_state=411)
    svd.fit(mat)
    x = svd.transform(mat)
    v = svd.transform(tf.transform(val))
    mu = x.mean(0)
    sv = svd.singular_values_
    best = None
    for power in (0.0, 0.5, 1.0):
        f = normalize((x - mu) / sv**power)
        for reg in (0.1, 10, 100):
            R = basis(f, y, k, reg)
            for scale in (0.35, 0.65, 0.85, 0.96):
                z = transform(v, sv, power, mu, scale)
                p = distribution(apply(z, R), k)
                hit = float((p.argmax(1) == b).mean())
                if not best or hit > best[0]:
                    best = hit, power, reg, scale, R, p
    hit, power, reg, scale, R, p = best
    print(task, "validation", hit, power, reg, scale, flush=True)
    t = temperature(p, b)
    ck = out / (task + ".npz")
    np.savez(
        ck,
        reflections=R,
        scale=scale,
        power=power,
        reg=reg,
        mean=mu,
        singular=sv,
        temperature=t,
        qubits=W,
        amplitude_dimension=D,
    )
    np.savez(
        out / (task + "-encoder.npz"),
        idf=tf.idf_,
        terms=tf.get_feature_names_out().astype(str),
        projection=svd.components_,
        qubits=W,
        amplitude_dimension=D,
    )
    return tf, svd, mu, sv, power, scale, R, t


def control(task, f, c, out):
    from bench import vector, fit

    x = np.stack([vector(s) for s, y in f])
    y = np.array([v for s, v in f])
    a = np.stack([vector(s) for s, y in c])
    b = np.array([v for s, v in c])
    k = max(y) + 1
    old = fit(x, y, k)
    p = distribution(apply(a, old), k)
    print("old", task, (p.argmax(1) == b).mean(), flush=True)
    x = x[:, 1:]
    a = a[:, 1:]
    mu = x.mean(0)
    x = normalize(x - mu)
    a = normalize(a - mu)
    best = None
    for reg in (0.1, 10, 100):
        R = basis(x, y, k, reg)
        for scale in (0.35, 0.65, 0.85, 0.96):
            z = np.column_stack([np.full(len(a), np.sqrt(1 - scale**2)), scale * a])
            p = distribution(apply(z, R), k)
            hit = float((p.argmax(1) == b).mean())
            if not best or hit > best[0]:
                best = hit, scale, reg, R
    hit, scale, reg, R = best
    print("new", task, hit, scale, reg, flush=True)
    z = np.column_stack([np.full(len(a), np.sqrt(1 - scale**2)), scale * a])
    t = temperature(distribution(apply(z, R), k), b)
    np.savez(
        out / (task + "-hash.npz"), reflections=R, scale=scale, mean=mu, temperature=t,
        qubits=W, amplitude_dimension=D
    )


def embed(task, out, text):
    with np.load(out / (task + "-encoder.npz")) as enc:
        tf = TfidfVectorizer(
            sublinear_tf=True,
            ngram_range=(1, 2),
            vocabulary=enc["terms"].tolist(),
            stop_words="english" if task == "ag" else None,
        )
        if "qubits" in enc and int(enc["qubits"]) != W:
            raise ValueError("Encoder width does not match LAYA_QUBITS")
        projection = enc["projection"]
        if projection.shape[0] != D - 1:
            raise ValueError("Encoder feature dimension does not match LAYA_QUBITS")
        tf.idf_ = enc["idf"]
        return tf.transform(text) @ projection.T


def evaluate(task, test, ids, out, hashed=False):
    import zlib

    key = task + "-hash" if hashed else task
    ck = out / (key + ".npz")
    model = dict(np.load(ck))
    if "qubits" in model and int(model["qubits"]) != W:
        raise ValueError("Checkpoint width does not match LAYA_QUBITS")
    R = model["reflections"]
    k = len(R)
    text, truth = zip(*test)
    truth = np.array(truth)
    if hashed:
        from bench import vector

        z = transform(
            np.stack([vector(s)[1:] for s in text]),
            np.ones(D - 1),
            0,
            model["mean"],
            model["scale"],
        )
    else:
        z = transform(
            embed(task, out, text),
            model["singular"],
            model["power"],
            model["mean"],
            model["scale"],
        )
    np.testing.assert_allclose((z * z).sum(1), 1, atol=1e-10)
    p = distribution(apply(z, R), k)
    mask = np.ones(len(test), bool)
    mask[ids] = False
    result = {
        "qubits": W,
        "amplitude_dimension": D,
        "feature_dimension": D - 1,
        "ideal_remaining_accuracy": float((p[mask].argmax(1) == truth[mask]).mean()),
        "remaining_n": int(mask.sum()),
        "ideal_full_accuracy": float((p.argmax(1) == truth).mean()),
    }
    extra = random.Random(921).sample(np.flatnonzero(mask).tolist(), 400)
    for name, subset, offset in [("original", ids, 0), ("fresh", extra, 10000000)]:
        cost, rows = batch(
            z[subset],
            R,
            20000000 + (zlib.crc32(task.encode()) % 1800) * 1000000 + offset,
        )
        for r, i in zip(rows, subset, strict=True):
            r.update(test_index=i, label=int(truth[i]))
            np.testing.assert_allclose(p[i], r["p"], atol=1e-10, rtol=0)
        save(out / (key + "-" + name + ".json"), rows)
        result[name] = score(
            task, rows, float(model.get("temperature", 1.0)), ck.stat().st_size
        )
        result["encoder_bytes"] = (
            0 if hashed else (out / (task + "-encoder.npz")).stat().st_size
        )
        result["resources"] = cost
        save(out / (key + "-summary.json"), result)
        print(task, name, result[name], flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--task", required=True, choices=["ag", "bank"])
    parser.add_argument(
        "--encoder", choices=["selected", "svd", "hash"], default="selected"
    )
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if W not in (7, 8):
        raise ValueError("The semantic text experiment supports 7 or 8 qubits")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    task, src = next(datasets([args.task], out))
    f, c, ids = split(src)
    hashed = args.encoder == "hash" or (args.encoder == "selected" and task == "bank")
    key = task + "-hash" if hashed else task
    if not args.evaluate_only:
        if (out / (key + ".npz")).exists():
            raise FileExistsError("Use a new output directory")
        if hashed:
            control(task, f, c, out)
        else:
            train(task, f, c, out)
    evaluate(task, src[1], ids, out, hashed)
