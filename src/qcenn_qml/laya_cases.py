"""Official Laya splits, typed targets and offline fixtures."""
from collections import defaultdict
import json
import time

import numpy as np

from .laya_encoding import canonical, schema

DATASET="LocalLLaMA/typed-decisions"
TEACHER="convaiinnovations/laya-typed-decisions"
WORKFLOWS=("agent_trace_observability","customer_service","invoice_processing","security_incidents")
SPLITS=("train","validation","test")
def obj(x): return json.loads(x) if isinstance(x,str) else x
def probs(answer,q,labels):
    if q["type"]=="noul" and "noul" in answer:
        v=float(answer["noul"]); p=np.array([1-v,v],dtype=np.float64)
    else:
        raw=answer["probabilities"]
        if not isinstance(raw,dict): raise ValueError("Expected probability mapping")
        raw={str(k):v for k,v in raw.items()}
        if set(raw)!=set(labels): raise ValueError("Probability keys differ from schema")
        p=np.array([raw[k] for k in labels],dtype=np.float64)
    if not np.isfinite(p).all() or (p<0).any() or (p>1.00001).any() or abs(p.sum()-1)>.005:
        raise ValueError("Invalid probability distribution")
    return p/p.sum()

def synthetic_cases():
    # Pure CI fixtures: not Laya predictions and not the real benchmark.
    cases={s:[] for s in SPLITS}
    for split,n in zip(SPLITS,(24,8,8)):
        for i in range(n):
            q={"department":{"type":"choice","instructions":"Choose category","criteria":{"a":"first","b":"second","c":"third"}},
               "review":{"type":"noul","instructions":"Review required?"},
               "urgency":{"type":"score","instructions":"Urgency","criteria":["low","medium","high"]}}
            state={"ticket":f"{split}-{i}","category":i%3,"review":bool(i%2)}
            g={}
            for key,question in q.items():
                labels=schema(question); p=np.full(len(labels),.1/(len(labels)-1)); p[i%len(labels)]=.9
                g[key]={"label":labels[i%len(labels)],"probabilities":dict(zip(labels,p.tolist()))}
            cases[split].append({"id":f"{split}-{i}","workflow":"synthetic","state":state,"questions":q,"gold":g})
    return cases

def official_cases(revision,seed):
    from datasets import load_dataset
    cases={s:[] for s in SPLITS}
    for w in WORKFLOWS:
        rows={}
        for s in ("train","test"):
            ds=load_dataset(DATASET,w,split=s,revision=revision)
            if len(ds)!=(300 if s=="train" else 100): raise RuntimeError("Unexpected official split size: "+w+" "+s)
            rows[s]=[{"id":r["id"],"workflow":w,"state":obj(r["state"]),"questions":obj(r["questions"]),"gold":obj(r["gold"])} for r in ds]
        idx=np.random.default_rng(seed+WORKFLOWS.index(w)).permutation(300); val=set(idx[:60])
        cases["train"].extend(r for i,r in enumerate(rows["train"]) if i not in val)
        cases["validation"].extend(r for i,r in enumerate(rows["train"]) if i in val)
        cases["test"].extend(rows["test"])
    return cases

def collect_teacher(cases,agent,batch):
    result={}; tick=time.perf_counter()
    for split,rows in cases.items():
        groups=defaultdict(list)
        for row in rows: groups[canonical(row["questions"])].append(row)
        for key,group in groups.items():
            q=json.loads(key)
            for start in range(0,len(group),batch):
                chunk=group[start:start+batch]
                answers=agent.predict_batch([r["state"] for r in chunk],q,batch_size=batch)
                if len(answers)!=len(chunk): raise RuntimeError("Incomplete teacher batch")
                for row,response in zip(chunk,answers,strict=True):
                    a=response["answers"]
                    if set(a)!=set(q): raise RuntimeError("Incomplete teacher answers")
                    result[row["id"]]={k:probs(a[k],q[k],schema(q[k])).tolist() for k in q}
                print("TEACHER",split,len(result),flush=True)
    return result,time.perf_counter()-tick
