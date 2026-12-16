"""Public Parquet only. No dataset scripts or remote model code."""

from pathlib import Path
from collections import Counter, defaultdict
import hashlib, json, os
import pyarrow.parquet as pq

specs = ("ag", "emotion", "bank", "massive")


def files(task):
    from huggingface_hub import hf_hub_download

    data = json.loads(Path(__file__).with_name("sources.json").read_text())[task]
    repo = data["repo"]
    paths = {}
    checks = {}
    for split, names in data["files"].items():
        paths[split] = []
        for name in names:
            f = Path(
                hf_hub_download(
                    repo,
                    filename=name,
                    revision=data["revision"],
                    repo_type="dataset",
                    local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
                )
            )
            with f.open("rb") as stream:
                checks[name] = hashlib.file_digest(stream, "sha256").hexdigest()
            paths[split].append(f)
    if data["checksums"] != checks:
        raise ValueError("Parquet checksum changed")
    data["checksums"] = checks

    return paths, data


def read(paths, cols):
    for f in paths:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=8192, columns=cols):
            d = batch.to_pydict()
            yield from zip(*(d[c] for c in cols), strict=True)


def datasets(tasks, out):
    for task in specs:
        if task not in tasks:
            continue
        print("Preparing", task, flush=True)
        paths, meta = files(task)
        if task != "massive":
            (out / (task + "-source.json")).write_text(json.dumps(meta, indent=2))
            yield (
                task,
                tuple(
                    list(read(paths[s], ["text", "label"])) for s in ("train", "test")
                ),
            )
        else:
            cols = ["locale", "utt", "intent"]
            freq = Counter(
                y for lang, text, y in read(paths["train"], cols) if lang == "en-US"
            )
            if len(freq) < 20:
                raise ValueError("Missing English train intents")
            labels = sorted(freq, key=lambda y: (-freq[y], y))[:20]
            ids = {y: i for i, y in enumerate(labels)}
            groups = defaultdict(lambda: ([], []))
            for j, s in enumerate(("train", "test")):
                for lang, text, y in read(paths[s], cols):
                    if y in ids:
                        groups[lang][j].append((text, ids[y]))
            if len(groups) != 51:
                raise ValueError(
                    f"Expected MASSIVE 1.0 with 51 locales, found {len(groups)}"
                )
            meta.update(intent_ids=labels, locales=sorted(groups))
            (out / "massive-source.json").write_text(json.dumps(meta, indent=2))
            for lang, src in sorted(groups.items()):
                yield "massive-" + lang, src


if __name__ == "__main__":
    for task in specs:
        print(task, files(task)[1]["revision"], flush=True)
