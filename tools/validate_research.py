"""Offline release checks. Run from any directory after rendering the catalog."""
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qcenn_qml.evidence import CLASSES, FIELDS, digest

STATES = {"Implemented", "Smoke-tested", "Simulator-validated", "Measured-simulator-validated",
          "Experimentally evaluated", "Quality gate passed", "Quality gate failed", "Incomplete",
          "Archived", "Deprecated", "Physical-QPU-validated"}


def require(ok, where):
    if not ok:
        raise ValueError(f"Invalid research metadata: {where}")


def sha(value, length=64):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value)


def finite(value):
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, list):
        return all(finite(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def validate(registry, ledger, manifest):
    require(all(x["schema_version"] == 1 for x in (registry, ledger, manifest)), "schema version")
    models = {m["id"]: m for m in registry["models"]}
    require(len(models) == len(registry["models"]), "duplicate model")
    require(set(registry["families"]) == set("ABCDEF"), "families")
    records = {r["id"]: r for r in ledger["experiments"]}
    require(len(records) == len(ledger["experiments"]), "duplicate record")
    for key, src in manifest["sources"].items():
        require(sha(src["sha256"]) and src["bytes"] > 0, key)
        if key.startswith(("results/", "evidence/", "laya-bench/", "laya-v090/")):
            require(digest(ROOT / key) == src["sha256"], key)
    for name, row in records.items():
        require(set(FIELDS) <= row.keys() and row["classification"] in CLASSES, name)
        require(isinstance(row["metrics"], dict) and finite(row), name)
        src = row["source"]
        require(src in manifest["sources"] or
                (row["classification"] == "user-reported" and src.startswith("User transcript ")) or
                (row["classification"] == "historical" and src.startswith("https://github.com/")), name)
        if row["classification"] == "verified-raw":
            require(src.startswith("evidence/") and str(Path(src).with_name("raw-evidence.tar.gz"))
                    in manifest["sources"], name)
        for k, length in (("git_commit", 40), ("checkpoint_sha256", 64)):
            require(row[k] is None or sha(row[k], length), (name, k))
        for k in FIELDS[11:-1]:
            require(row[k] is None or (type(row[k]) in (int, float) and row[k] >= 0), (name, k))
        if row["acceptance"] is not None:
            require(row["acceptance"] <= 1, name)
        if row["accepted_shots"] is not None and row["shots"] is not None:
            require(row["accepted_shots"] <= row["shots"], name)
        m = models[row["model_id"]]
        require(row["architecture_version"] == m["architecture_version"] and
                f"results/summaries/experiments.json#{name}" in m["evidence"], name)
    required = set("""name architecture_version predecessors successors objective architecture
        logical_qubits circuit_execution training classical_dependencies teacher backbone tokenizer
        datasets benchmarks checkpoint backends generation documentation implementation evidence
        hugging_face zenodo_doi implementation_status validation_status limitations""".split())
    for key, m in models.items():
        require(re.fullmatch("[a-z0-9]+(?:[.-][a-z0-9]+)*", key) and required <= m.keys(), key)
        require(m["family"] in registry["families"] and m["implementation_status"] in STATES
                and m["validation_status"] in STATES, key)
        if m["hugging_face"]:
            require(sha(m["hub_revision"], 40), key)
        for ref in m["evidence"]:
            require(ref.split("#")[-1] in records, ref)
        for field, rev in (("predecessors", "successors"), ("successors", "predecessors")):
            for other in m[field]:
                require(other != key and key in models[other][rev], (key, other))
        for file in [m["documentation"], m["protocol"], *m["implementation"], *m["tests"]]:
            require((ROOT / file).is_file() and (ROOT / file).resolve().is_relative_to(ROOT), file)
        for action, cmd in m["commands"].items():
            require(action in {"train", "evaluate", "verify", "generate", "export"}
                    and cmd[0] in {"python", "bash"} and "publish" not in cmd, key)
            if cmd[1] != "-m":
                require((ROOT / cmd[1]).is_file(), cmd)
        if m["implementation_status"] == "Deprecated":
            require(not m["commands"], key)
    q = models["qcenn-v8.9-quantum-first"]
    require(q["backbone"] is None and q["logical_qubits"] == "32"
            and q["commands"]["generate"][1] == "scripts/v890_quantum.sh", q["id"])
    require(models["qcenn-v8.9-hybrid"]["backbone"] and models["qcenn-v8.8"]["backbone"], "backbones")


def links():
    paths = subprocess.check_output(["git", "ls-files", "-z", "--", "*.md"], cwd=ROOT).decode()
    errors = []
    for path in filter(None, paths.split("\0")):
        file = ROOT / path
        content = re.sub(r"```.*?```", "", file.read_text(encoding="utf-8"), flags=re.S)
        for link in re.findall(r"\]\(([^()\s]+)\)", content):
            if re.match(r"[a-z]+:", link):
                continue
            name, _, anchor = unquote(link).partition("#")
            target = (file.parent / name).resolve() if name else file
            if not target.is_relative_to(ROOT) or not target.exists():
                errors.append((path, link))
            elif anchor and target.suffix == ".md":
                text = target.read_text(encoding="utf-8")
                anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                           for h in re.findall(r"^#+ (.+)$", text, re.M)}
                if anchor not in anchors and f'id="{anchor}"' not in text:
                    errors.append((path, link))
    require(not errors, errors[:25])


def main():
    def read(path):
        return json.loads((ROOT / path).read_bytes())
    validate(read("configs/model-registry.json"), read("results/summaries/experiments.json"),
             read("evidence/manifests/sources.json"))
    links()
    for path in (ROOT / "docs/results").glob("*.svg"):
        ElementTree.parse(path)
    for surname in ("Tavakkoli", "Mohsenzadegan"):
        for path in ("NOTICE.md", "CITATION.cff", "pyproject.toml", "README.md"):
            require(surname in (ROOT / path).read_text(encoding="utf-8"), path)
    require("LicenseRef-QCeNN-QML-NC-Commercial" in (ROOT / "pyproject.toml").read_text(), "license")
    subprocess.run([sys.executable, "tools/render_catalog.py", "--check"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
