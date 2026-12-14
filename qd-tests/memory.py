"""Intervene on pairs of memory wires in all subsets. No retraining or wire removal."""
import argparse, itertools
from pathlib import Path
import torch
import run_qcenn_v890_quantum as w

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('runs',type=Path,nargs='+')
    parser.add_argument('--device',default='cpu')
    a=parser.parse_args()
    _,data,_=w.cache_load(a.cache,True)
    d=data['test']
    first=w.first_blocks(d)
    f=dict(prompt=d['prompt'][first],answer=d['answer'][first])
    index=w.target_index(f)
    x,p,y=w.corrupt(f,index,'diffusion',torch.Generator(),full_mask_fraction=1.,causal_fraction=0.)
    for path in a.runs:
        m,tok,r=w.restore(path,a.device)
        if w.sha(a.cache/'cache.json')!=r['cache_sha256']: raise ValueError('wrong cache')
        base=m.rotate
        output=dict(checkpoint_sha256=r['checkpoint_sha256'],targets=len(y),subsets={})
        for mask in itertools.product((0,1),repeat=4):
            keep=torch.tensor(mask,device=a.device).reshape(1,4,1)
            m.rotate=lambda state,theta: base(state,theta*keep)
            vals=torch.cat([-m(xx.to(a.device),pp.to(a.device),yy.to(a.device)).cpu().double()
                             for xx,pp,yy in zip(x.split(64),p.split(64),y.split(64),strict=True)])
            if not torch.isfinite(vals).all(): raise RuntimeError('invalid loss')
            output['subsets'][''.join(map(str,mask))]=float(vals.mean())
        history=w.read(path/'history.json')
        if history['checkpoint']!=r['checkpoint_sha256'] or abs(sum(history[str(m.context)])/len(y)-output['subsets']['1111'])>1e-5:
            raise RuntimeError('all-active mismatch')
        w.write(path/'memory.json',output)
        print(path,[sum(v for k,v in output['subsets'].items() if k.count('1')==i)/
                    sum(k.count('1')==i for k in output['subsets']) for i in range(5)],flush=True)
if __name__=='__main__': main()
