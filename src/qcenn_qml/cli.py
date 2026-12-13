"""Discover studies and run their original entry points from a trusted checkout."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig

from . import evidence


def registry():
    here = Path(__file__).resolve()
    for folder in (here.parents[2] / "configs", here.parents[1] / "share/qcenn-qml",
                   Path(sysconfig.get_path("data")) / "share/qcenn-qml"):
        file = folder / "model-registry.json"
        if file.is_file():
            return json.loads(file.read_text(encoding="utf-8"))
    raise FileNotFoundError("Reinstall qcenn-qml with configs/model-registry.json")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qcenn", allow_abbrev=False)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("list-models").add_argument("--family", choices=list("ABCDEF"))
    evidence.arguments(subs.add_parser("collect-evidence", allow_abbrev=False))
    for action in ("describe", "train", "generate", "evaluate", "verify", "export"):
        sub = subs.add_parser(action, allow_abbrev=False,
                              description="Pass original runner options after --")
        sub.add_argument("--model", required=True)
        if action != "describe":
            sub.add_argument("--dry-run", action="store_true")
        if action == "evaluate":
            sub.add_argument("--benchmark", choices=["fast50"])
    args, extra = parser.parse_known_args(argv)
    if args.action in {"list-models", "describe", "collect-evidence"} and extra:
        parser.error("unexpected arguments")
    if args.action == "collect-evidence":
        return evidence.collect(args)
    models = {r["id"]: r for r in registry()["models"]}
    if args.action == "list-models":
        for key, row in models.items():
            if args.family is None or args.family == row["family"]:
                print(row["family"], key, row["name"], ", ".join(row["commands"]), sep="\t")
        return 0
    if args.model not in models:
        parser.error("unknown ID, see qcenn list-models")
    row = models[args.model]
    if args.action == "describe":
        print(json.dumps(row, indent=2, ensure_ascii=False))
        return 0
    command = row["commands"].get(args.action)
    if not command or (getattr(args, "benchmark", None) and args.benchmark not in command):
        parser.error(f"unsupported action or benchmark for {args.model}. See {row['protocol']}")
    if extra[:1] == ["--"]:
        extra = extra[1:]
    cmd = command + extra
    if cmd[0] == "python":
        cmd[0] = sys.executable
    if args.dry_run:
        print(shlex.join(cmd))
        return 0
    if command[1] != "-m" or command[2] == "pytest":
        if not Path("configs/model-registry.json").is_file():
            parser.error("run this study from the QCeNN-QML checkout root")
    env = os.environ.copy()
    env.setdefault("PY", sys.executable)
    env["PYTHONPATH"] = os.pathsep.join(["src", "scripts", "examples", *(
        [env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])])
    return subprocess.run(cmd, env=env, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
