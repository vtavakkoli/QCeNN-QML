#!/usr/bin/env python
"""V6.3.1 standalone compiler entry point."""
from pathlib import Path
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
if __name__=="__main__":
    os.execv(sys.executable,[sys.executable,"-u",str(ROOT/"scripts"/"run_qcenn32_v631.py"),*sys.argv[1:]])
