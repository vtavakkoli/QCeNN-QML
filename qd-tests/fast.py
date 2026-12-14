"""Freeze a local seven-task panel once. Batch the native continuation scores."""
import argparse, math
from pathlib import Path
from types import SimpleNamespace
import torch
import run_qcenn_v890_quantum as w
from evaluate import restore


@torch.no_grad()
def score_many(m,tok,requests,batch=128):
    # Keep one option mean per request and mask the target even for pseudo-likelihood.
    rows=[]; gold=[]; pos=[]; owner=[]
    for i,(prefix,choice,bi) in enumerate(requests):
        tokens=tok.encode(choice,add_special_tokens=False)
        if not tokens: raise ValueError('empty option')
        for off in range(0,len(tokens),m.block):
            h=(prefix+tokens[:off])[-m.context:]
            h=[w.PAD]*(m.context-len(h))+h
            b=tokens[off:off+m.block]
            for j,y in enumerate(b):
                a=b.copy() if bi else b[:j]
                a+=[w.MASK]*(m.block-len(a))
                a[j]=w.MASK
                rows.append(h+a); gold.append(y); pos.append(j); owner.append(i)
    device=m.embedding.device
    x,p,t=map(torch.tensor,(rows,pos,gold))
    lp=torch.cat([m(xx.to(device),pp.to(device),tt.to(device)).cpu() for xx,pp,tt
                  in zip(x.split(batch),p.split(batch),t.split(batch),strict=True)])
    if not torch.isfinite(lp).all(): raise ValueError('nonfinite scores')
    groups=torch.tensor(owner)
    return (torch.bincount(groups,weights=lp.double())/torch.bincount(groups)).tolist()


def panel(root,task):
    from evaluate_qwen35_reference import get_task
    path=root/'panels'/(task+'.json')
    if not path.exists():
        from huggingface_hub import HfApi
        from unittest.mock import patch
        lock=w.read(Path(__file__).with_name("panel_ids.json"))[task]
        original=HfApi.dataset_info
        def pinned(api,*args,**kwargs):
            kwargs["revision"]=lock["revision"]
            return original(api,*args,**kwargs)
        with patch.object(HfApi,"dataset_info",pinned):
            items,meta=get_task(task,SimpleNamespace(limit=50,seed=12345,gpqa_csv=None))
        if meta["revision"]!=lock["revision"]: raise RuntimeError("Revision mismatch")
        w.write(path,dict(task=task,items=items,manifest=meta))
    record=w.read(path)
    items=record['items']
    if record['task']!=task or len(items)!=50 or len(set(str(x['id']) for x in items))!=50:
        raise RuntimeError("Need 50 distinct items per task")
    from run_qcenn_v650 import item_hash
    lock=w.read(Path(__file__).with_name("panel_ids.json"))[task]
    if [item_hash(item) for item in items]!=lock['ids']:
        raise RuntimeError(f"Different question set for {task}. Restore the published dataset revision {lock['revision']}.")
    return record


def evaluate_task(m,tok,r,record,path):
    from evaluate_qwen35_reference import mc_prompt
    from run_qcenn_v650 import item_hash
    items=record['items']; task=record['task']; rows=[]
    for i,item in enumerate(items):
        choices=item['choices']
        def prefix(row):
            return w.prompt_ids(tok,mc_prompt(row,letters=task!='piqa'))
        other=next(items[(i+j)%50] for j in range(1,50) if items[(i+j)%50]['question']!=item['question'])
        h=prefix(item)
        blind=w.prompt_ids(tok,"Choose the correct answer.")
        wrong=prefix(dict(item, question=other['question']))
        requests=[(p,choice,b) for p,b in [(h,False),(h,True),(blind,False),(wrong,False)] for choice in choices]
        scores=score_many(m,tok,requests)
        n=len(choices)
        if n<2 or not 0<=int(item['gold'])<n: raise ValueError("invalid choices")
        row=dict(id=str(item['id']),gold=int(item['gold']),item_sha256=item_hash(item),prompt_tokens=len(h),
                 shuffled_question_id=str(other['id']),prefix_truncated=len(h)>m.context)
        for j,k in enumerate(['','denoise_','blind_','shuffled_']):
            vals=scores[j*n:(j+1)*n]
            row[k+'scores']=vals
            row[k+'prediction']=max(range(n),key=vals.__getitem__)
        rows.append(row)
    report=dict(version=r['version'],status='COMPLETE_DIAGNOSTIC',task=task,manifest=record['manifest'],
                checkpoint_sha256=r['checkpoint_sha256'],n=50,rows=rows,
                random_choice_baseline=sum(1/len(x['scores']) for x in rows)/50,
                truncated=sum(x['prefix_truncated'] for x in rows))
    for k in ('','denoise_','blind_','shuffled_'):
        report[k+'accuracy']=sum(x[k+'prediction']==x['gold'] for x in rows)/50
    w.write(path,report)
    print(path,report['accuracy'],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--one',type=Path,help="A single already-trained run directory")
    a=parser.parse_args()
    panels=[panel(a.root,t) for t in w.TASKS]
    if a.prepare_only: return
    if a.one:
        m,tok,r=restore(a.one,a.device)
        if r.get('answer_space'): raise ValueError('expected native answer encoding')
        for record in panels:
            evaluate_task(m,tok,r,record,a.one/('fast50-'+record['task']+'.json'))
        return
    for level in ['kd0','kd35']:
        for name in ['linked','independent','dephased','causal']:
            for seed in range(890,895):
                d=a.root/level/f'{name}-{seed}'
                m,tok,r=restore(d,a.device)
                if r.get('answer_space'): raise ValueError("expected native answer encoding")
                for record in panels:
                    path=d/('fast50-'+record['task']+'.json')
                    if not path.exists(): evaluate_task(m,tok,r,record,path)

if __name__=='__main__': main()
