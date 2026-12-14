"""Preserve upstream Aer settings and measurement. Contract saved MPS from both ends."""
import run_qcenn_v870 as previous
import run_qcenn_v890_quantum as runner
from aer_check import mps_output
if __name__=="__main__":
    previous.mps_output=mps_output
    runner.main()
