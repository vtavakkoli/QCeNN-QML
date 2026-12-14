"""Descriptive pilot and locked final-study summaries. No best-test selection."""
import argparse, json, hashlib, math
from pathlib import Path
import numpy as np

def load(p):
    return json.loads(p.read_bytes())

def require(val, why):
    if not val:
        raise RuntimeError(str(why))

def bootstrap(ds, n):
    # One row per prompt, or per fixed WikiText window. Seeds are fixed.
    rng=np.random.default_rng(128890)
    out=[]
    for _ in range(100):
        idx=rng.integers(len(ds),size=(100,len(ds)))
        out.extend(ds[idx].sum(1)/n[idx].sum(1))
    return np.quantile(out,[.025,.975]).tolist()

def summarize(root, arms, seeds, fast=False, steps=None):
    results={}
    runs={}
    reference={}
    for arm in arms:
        runs[arm]=[]
        for seed in seeds:
            path=root/f"{arm}-{seed}"
            r=load(path/"training.json")
            a=load(path/"analysis.json")
            require(r['status']=='COMPLETE_CANDIDATE' and r['checkpoint_sha256']==a['sha'] and
                    r['args']['seed']==seed and r['config']==a['config'] and
                    r['mode']==('ar' if arm=='causal' else 'diffusion') and
                    r['config']['linked']==(arm not in ('independent','flatind')) and
                    ('dephased' in r['version'])==(arm=='dephased') and
                    r['args']['prior_alpha']==(0 if arm in ('flat','flatind') else .1), path)
            if steps:
                require(r['steps_completed']==steps, path)
            if fast:
                require(r['kd_weight']==(.35 if root.name=='kd35' else 0),path)
                require(len(a['gen'])==512 and a['tokens']==64, path)
                a['fast']={}
                for task in ('mmlu-pro','piqa','mmmlu-de','mmlu-redux-ok','ceval','supergpqa','mmlu-prox-de'):
                    b=load(path/f'fast50-{task}.json')
                    ids=[(row['id'],row['item_sha256'],row['gold']) for row in b['rows']]
                    require(b['task']==task and b['checkpoint_sha256']==a['sha'] and b['n']==len(ids)==50
                            and len(set(t[0] for t in ids))==50 and b['status']=='COMPLETE_DIAGNOSTIC',path)
                    require(reference.setdefault(task,ids)==ids,task)
                    a['fast'][task]={k:b[k] for k in ('accuracy','denoise_accuracy','blind_accuracy',
                                                       'shuffled_accuracy','random_choice_baseline','truncated')}
            require(reference.setdefault('cache',r['cache_sha256'])==r['cache_sha256'],path)
            runs[arm].append(a)
        panel=runs[arm]
        results[arm]={}
        for k in ['ar','mixed','full','wiki']:
            n=np.array(panel[0][k]['counts'])
            require(np.all(n>0) and all(t[k]['counts']==runs[arms[0]][0][k]['counts'] for t in panel), k)
            vals=np.array([sum(t[k]['sums'])/n.sum() for t in panel])
            results[arm][k]=dict(seed_means=vals.tolist(),mean=float(vals.mean()),sd=float(vals.std(ddof=1)) if len(vals)>1 else None,
                                 unigram=float(sum(panel[0][k]['unigram'])/n.sum()),targets=int(n.sum()))
        gen=[i for t in panel for i in t['gen']]
        results[arm]['gen']={k:float(np.mean([i[k] for i in gen])) for k in gen[0]}
        results[arm]['gen']['n']=len(gen)
        queries=[i for t in panel for i in t['diag']['queries']]
        results[arm]['rank']={k:[float(fn([i[k] for i in queries])) for fn in (min,np.median,max)] for k in queries[0]}
        if fast:
            results[arm]['fast']={task:{k:float(np.mean([t['fast'][task][k] for t in panel]))
             for k in panel[0]['fast'][task]} for task in panel[0]['fast']}
    pairs={}
    for left,right in [('linked','independent'),('linked','dephased'),('flat','flatind'),
                       ('linked','flat'),('linked','causal')]:
        if not {left,right}<=set(arms): continue
        key=left+'-'+right
        pairs[key]={}
        for k in ['ar','full','mixed','wiki']:
            x=np.array([a[k]['sums'] for a in runs[left]])-np.array([a[k]['sums'] for a in runs[right]])
            n=np.array(runs[left][0][k]['counts'])
            pairs[key][k]=dict(delta=float(x.mean(0).sum()/n.sum()),interval=bootstrap(x.mean(0),n),
                               by_seed=(x.sum(1)/n.sum()).tolist())
    return dict(arms=results,pairs=pairs,identity=reference,seeds=list(seeds))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('plan',choices=['pilot','final','smoke'])
    a=parser.parse_args()
    arms=['linked','independent','dephased','flat','flatind','causal']
    if a.plan=='final':
        report={p:summarize(a.root/p,arms[:3]+['causal'],range(890,895),True,8192) for p in ['kd0','kd35']}
        require(report['kd0']['identity']==report['kd35']['identity'],'different test panels')
        for arm in ['linked','independent']:
            c=load(a.root/'kd0'/f'{arm}-890'/'trace.json')
            require(len(c['rows'])==3 and max(r['tv'] for r in c['rows'])<1e-9 and
                    c['sha']==load(a.root/'kd0'/f'{arm}-890'/'analysis.json')['sha'],arm)
        report['whole_circuit']='Separate verification required. Check circuit-status.json.'
        report['distillation_delta']={}
        for arm in report['kd0']['arms']:
            report['distillation_delta'][arm]={}
            for k in ('ar','mixed','full','wiki'):
                x=[[load(a.root/kd/f'{arm}-{s}'/'analysis.json')[k] for s in range(890,895)] for kd in ('kd35','kd0')]
                n=np.array(x[0][0]['counts'])
                ds=np.array([np.subtract(i['sums'],j['sums']) for i,j in zip(*x,strict=True)]).mean(0)
                report['distillation_delta'][arm][k]=[float(ds.sum()/n.sum()),*bootstrap(ds,n)]
    else:
        smoke=a.plan=='smoke'
        report=summarize(a.root,arms[:3] if smoke else arms,range(890,891 if smoke else 893),False,4 if smoke else 512)
    path=a.root/'summary.json'
    path.write_text(json.dumps(report,indent=2,allow_nan=False))
    print("REPORT",path,"sha256",hashlib.sha256(path.read_bytes()).hexdigest())

if __name__=='__main__': main()
