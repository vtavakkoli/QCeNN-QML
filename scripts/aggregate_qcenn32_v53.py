#!/usr/bin/env python
"""Aggregate disjoint V5.3 generalization shards, preserving seed separation."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
from run_qcenn32_v53 import summary,gates

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports",nargs="+")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    groups=defaultdict(list)
    for path in a.reports:
        r=json.loads(Path(path).read_text())
        if r["configuration"]["experiment"]!="generalization" or r["status"] not in ("SHARD_PASS","SIMULATION_PASS","DIAGNOSTIC_PASS","QUALITY_FAILED"):
            raise RuntimeError("Incomplete or wrong experiment: "+path)
        groups[r["configuration"]["seed"]].append(r)
    result={"seeds":{}}
    common=None
    for seed,rs in sorted(groups.items()):
        r=rs[0]; c=r["configuration"]; ident=r["identity"]
        base=(ident,r["dataset"]["all_offsets"],c["window_seed"],c["shots"],c["seq_len"],c["windows"],
              c["min_top1"],c["max_logit_rmse"],c["max_nll_increase"],c["min_predictions"])
        if common is not None and common!=base: raise RuntimeError("Different seed-group configuration")
        common=base
        rows=[]; shards=set()
        for x in rs:
            y=x["configuration"]
            if x["identity"]!=ident or x["dataset"]["all_offsets"]!=r["dataset"]["all_offsets"] or any(y[k]!=c[k] for k in ("shots","seq_len","windows","shards","window_seed","min_top1","max_logit_rmse","max_nll_increase","min_predictions")):
                raise RuntimeError("Shard mismatch")
            if y["shard_index"] in shards: raise RuntimeError("Duplicate shard")
            shards.add(y["shard_index"]); rows.extend(x["rows"])
        if shards!=set(range(c["shards"])) or sorted(x["window"] for x in rows)!=list(range(c["windows"])):
            raise RuntimeError("Missing or repeated windows")
        s=summary(rows,seed)
        from types import SimpleNamespace
        fails=gates(s,SimpleNamespace(**c))
        if not r["dataset"]["independent_test_windows"] or s["predictions"]<c["min_predictions"]:
            fails.append("insufficient independent predictions")
        result["seeds"][str(seed)]={"summary":s,"quality_failures":fails,"quality_gate_passed":not fails,
            "circuits":sum(x["resources"]["circuits"] for x in rs),"shots":sum(x["resources"]["shots"] for x in rs)}
    result["quality_gate_passed"]=all(x["quality_gate_passed"] for x in result["seeds"].values())
    result["multiple_seed_validation"]=len(groups)>=2
    result["note"]="Same windows across seeds; do not treat repeated seeds as independent text examples."
    Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))
    if not result["quality_gate_passed"]: raise SystemExit(2)
if __name__=="__main__": main()
