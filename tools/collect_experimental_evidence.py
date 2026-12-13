"""Run directly from an LRZ checkout using only Python 3.10+."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qcenn_qml.evidence import main

if __name__ == "__main__":
    sys.exit(main())
