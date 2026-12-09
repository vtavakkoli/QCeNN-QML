#!/usr/bin/env python
"""Standalone V6.3.2 entry point."""
from pathlib import Path
import os
import sys
if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    os.execv(sys.executable,[sys.executable,"-u",str(root/"scripts"/"run_qcenn32_v632.py"),*sys.argv[1:]])
