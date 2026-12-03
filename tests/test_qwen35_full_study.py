import importlib.util
import json
from pathlib import Path

def test_full_study_partial_report(tmp_path):
    script=Path(__file__).resolve().parents[1]/"scripts"/"run_qwen35_full_study.py"
    spec=importlib.util.spec_from_file_location("full_study",script)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    state={"status":"FAILED","configuration":{"smoke":False},"stages":{},"error":"test"}
    module.summarize(tmp_path,state)
    report=json.loads((tmp_path/"summary.json").read_text())
    assert report["status"]=="FAILED"
    assert report["benchmarks"]["gpqa"]["trained_vs_untrained_pp"] is None
    assert "FAILED" in (tmp_path/"REPORT.md").read_text()
