"""Eight-wire fixed-gate study. Use only the development split. No Laya model required."""
from pathlib import Path
import json, csv, hashlib, re, sys, time
import numpy as np
from scipy.optimize import minimize
import pyarrow.parquet as pq
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

OUT=Path(sys.argv[1] if len(sys.argv)>1 else 'run')
OUT.mkdir(exist_ok=False)
N=8
S=4096
sim=AerSimulator(method='statevector',max_parallel_threads=1)
def inputs(state, question, b):
    # Signed, normalized hash of canonical bytes and tokens. No fitted weights.
    s=json.dumps(dict(state=state,question=question),sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
    x=np.zeros(128)
    def add(key,scale):
        h=int.from_bytes(hashlib.blake2b(key,digest_size=8,person=b'QCLaya40').digest(),'little')
        x[h%128]+=scale if h>>63 else -scale
    for i in range(len(s)): add(b'b:'+s[i:i+3],.25)
    words=[w.lower() for w in re.findall(rb'[A-Za-z0-9_]+|[^\x00-\x7f]+',s)]
    for i,w in enumerate(words):
        add(b'w:'+w,1)
        if i: add(b'p:'+words[i-1]+b':'+w,.7)
    x*=np.pi/max(1,np.linalg.norm(x))
    return np.array([a.sum() for a in np.array_split(x,N-b)])

def spec(k):
    b=(k-1).bit_length()
    return [(g,2**l-1,np.arange(2**l)*2**(b-l)+2**(b-l-1)<k)
            for l,g in enumerate(np.array_split(np.arange(N-b),b))]

def law(x,p,k):
    b=(k-1).bit_length()
    a=x+p[:N-b]
    prob=np.ones((len(a),1))
    for g,j,mask in spec(k):
        v=np.cos(a[:,g]).prod(1,keepdims=True)
        theta=p[N-b+j:N-b+j+len(mask)]
        r=(1-v*np.cos(theta))*.5*mask
        prob=np.stack([prob*(1-r),prob*r],axis=-1).reshape(len(x),-1)
    return prob[:,:k]

def multiplex(c,controls,out,angles):
    # Explicit Gray-order synthesis of a real uniformly controlled rotation.
    n=len(angles)
    for i in range(n):
        g=i^(i>>1)
        angle=sum(t*(-1)**((j&g).bit_count()) for j,t in enumerate(angles))/n
        c.ry(float(angle),out)
        if n>1:
            h=(i+1)%n
            c.cx(controls[(g^h^(h>>1)).bit_length()-1],out)

def emit(x,p,k):
    # Test-time forward. Data and fixed rotations are physically separate gates.
    b=(k-1).bit_length()
    c=QuantumCircuit(N,b)
    for j,val in enumerate(x):
        c.ry(float(val),j)
    for j,angle in enumerate(p[:N-b]):
        c.ry(float(angle),j)
    prefix=[]
    for level,(g,j,mask) in enumerate(spec(k)):
        for u,v in zip(g,g[1:]): c.cx(int(u),int(v))
        out=N-b+level
        multiplex(c,prefix[::-1],out,p[N-b+j:N-b+j+len(mask)]*mask)
        multiplex(c,prefix[::-1]+[int(g[-1])],out,np.r_[np.zeros(len(mask)),np.pi*mask])
        prefix.append(out)
    return c,prefix

def decision(q):
    return int(np.argmax(q)) if np.sum(q==np.max(q))==1 else -1

def fit(x,y,k):
    b=(k-1).bit_length()
    def loss(p,s):
        probs=law(x[s],p,k)
        return -np.log(np.maximum(1e-14,probs[np.arange(len(probs)),y[s]])).mean()
    rng=np.random.default_rng(42)
    trials=[]
    for i in range(4):
        initial=rng.uniform(-np.pi,np.pi,N-b+2**b-1)
        result=minimize(loss,initial,args=(slice(192),),method='L-BFGS-B',options=dict(maxiter=120))
        trials.append((loss(result.x,slice(192,240)),result.x))
    return min(trials,key=lambda t:t[0])

def main():
    frozen=[]
    held=[]
    t0=time.perf_counter()
    for path in sorted(Path('inputs').glob('*.parquet')):
        rows=pq.read_table(path,columns=['id','split','workflow','state','questions','gold']).to_pylist()
        assert len(rows)==len({r['id'] for r in rows})==300
        assert all(r['split']=='train' and r['workflow']==path.stem for r in rows)
        rows=[rows[i] for i in np.random.default_rng(411).permutation(300)]
        for r in rows:
            for field in ['questions','state','gold']:r[field]=json.loads(r[field])
        for key in sorted(rows[0]['questions']):
            q=rows[0]['questions'][key]
            assert all(q==r['questions'][key] for r in rows)
            labels={'noul':['false','true']}.get(q['type'])
            if labels is None:
                labels=sorted(q['criteria']) if q['type']=='choice' else list(map(str,range(len(q['criteria']))))
            k=len(labels)
            b=(k-1).bit_length()
            x=np.stack([inputs(r['state'],q,b) for r in rows])
            y=np.array([labels.index(str(r['gold'][key]['label']).lower()) for r in rows])
            loss,p=fit(x[:240],y[:240],k)
            prior=decision(np.bincount(y[:192],minlength=k))
            frozen.append(dict(workflow=path.stem,question=key,labels=labels,angles=p.tolist(),
                               validation_nll=loss,prior=prior,case_order=[r['id'] for r in rows]))
            held.append((x[240:],y[240:]))
    assert len(frozen)==20
    manifest=OUT/'gates.json'
    manifest.write_text(json.dumps(frozen,indent=2))
    t1=time.perf_counter()
    records=[]
    for item,(x,y) in zip(json.loads(manifest.read_text()),held,strict=True):
        k=len(item['labels'])
        p=np.array(item['angles'])
        probs=law(x,p,k)
        for i,v in enumerate(x):
            c,bits=emit(v,p,k)
            state=Statevector.from_instruction(c)
            ref=state.probabilities(bits[::-1])
            err=np.abs(ref-np.pad(probs[i],(0,len(ref)-k))).sum()/2
            assert err<1e-12
            c.measure(bits,list(reversed(range(len(bits)))))
            assert all(g.operation.name in ('ry','cx') for g in c.data[:-len(bits)])
            assert all(g.operation.name=='measure' for g in c.data[-len(bits):])
            seed=80000+len(records)
            counts=sim.run(c,shots=S,seed_simulator=seed).result().get_counts()
            assert sum(counts.values())==S and all(int(s,2)<k for s in counts)
            z=np.array([counts.get(format(j,'0%db'%len(bits)),0) for j in range(k)])
            records.append(dict(workflow=item['workflow'],question=item['question'],case=item['case_order'][240+i],
                seed=seed,observed=z.tolist(),label=int(y[i]),measured=decision(z),prior=item['prior'],
                exact=decision(probs[i]),probs=probs[i].tolist(),state_tv=float(err),width=c.num_qubits,
                cx=c.count_ops()['cx'],depth=c.depth()))
    assert len(records)==1200
    (OUT/'records.json').write_text(json.dumps(records))
    print('preparation and fit, then simulation with checks',t1-t0,time.perf_counter()-t1)
    print('max TV',max(r['state_tv'] for r in records),'depths',sorted(set(r['depth'] for r in records)))
    summarize(records)
def summarize(records):
    rows=[]
    for group in sorted(set(r['workflow'] for r in records))+['all']:
        arr=[r for r in records if r['workflow']==group or group=='all']
        rows.append(dict(group=group,n=len(arr),**{m:sum(r[m]==r['label'] for r in arr) for m in ['prior','exact','measured']},
                    retained=sum(r['measured']==r['exact'] and r['measured']>=0 for r in arr),
                    ties=sum(r['measured']==-1 for r in arr)))
    for row in rows: print(row)
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    diff=np.array([int(r['measured']==r['label'])-int(r['prior']==r['label']) for r in records]).reshape(4,5,60).mean(1)
    rng=np.random.default_rng(8041)
    draws=sum(w[rng.integers(60,size=(10000,60))].mean(1) for w in diff)/4
    print('measured - prior',diff.mean(),np.quantile(draws,[.025,.975]))
if __name__=='__main__':main()
