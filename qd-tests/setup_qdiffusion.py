#!/usr/bin/env python3
"""Run the V8.9 QCeNN-QDiffusion study directly from a checkout."""
import argparse
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def interpreter():
    override = os.environ.get("QDIFF_PY") or os.environ.get("PY")
    local = ROOT / ".venv-qcenn/bin/python"
    candidate = override or (str(local) if local.is_file() else sys.executable)
    found = shutil.which(os.path.expanduser(candidate))
    if not found:
        raise SystemExit(f"Cannot execute {candidate!r}. Set QDIFF_PY to your Python executable.")
    # Resolving the last symlink would bypass virtualenv's pyvenv.cfg.
    return os.path.abspath(found)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", choices=("setup", "check", "smoke", "pilot", "final"),
                        default="setup", nargs="?", help="setup checks the runtime, check adds offline tests")
    parser.add_argument("--out", type=Path, help="override this plan's output directory")
    args = parser.parse_args()
    env = os.environ.copy()
    env["PY"] = interpreter()
    # Do not let an exported OUT from a different LRZ job mix two plans.
    out = args.out or ROOT / "results" / ("qdiffusion-" + args.plan)
    env["OUT"] = str(out.expanduser().absolute())
    print("QDIFFUSION", args.plan, "Python", env["PY"], flush=True)
    if args.plan not in ("setup", "check"):
        print("OUTPUT", env["OUT"], flush=True)
    os.chdir(ROOT)
    os.execvpe("bash", ["bash", "qd-tests/run.sh", args.plan], env)


if __name__ == "__main__":
    main()
