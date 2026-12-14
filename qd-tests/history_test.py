"""First-block test. Drop earlier history in place or rotate entire prompts by one."""
import argparse
from pathlib import Path
import torch
import run_qcenn_v890_quantum as w
from evaluate import restore

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("runs", type=Path, nargs='+')
    parser.add_argument("--device", default='cpu')
    a=parser.parse_args()
    _,data,_=w.cache_load(a.cache,True)
    d=data['test']
    first=w.first_blocks(d)
    prompts=d['prompt'][first]
    xs,ys=(d['answer'][first]>=0).nonzero(as_tuple=True)
    y=d['answer'][first][xs,ys]
    for path in a.runs:
        m,tok,r=restore(path,a.device)
        if r['cache_sha256']!=w.sha(a.cache/'cache.json'): raise RuntimeError("cache mismatch")
        out={'checkpoint':r['checkpoint_sha256'],'counts':torch.bincount(xs).tolist()}
        for k in sorted(set([0,16,32,64,m.context]))+['rotated']:
            if k=='rotated':
                h=prompts.roll(1,0)
            else:
                h=prompts.clone()
                h[:,:max(0,m.context-k)]=w.PAD
            x=torch.cat([h[xs],torch.full((len(y),m.block),w.MASK)],dim=1)
            loss=torch.cat([-m(xx.to(a.device),pp.to(a.device),yy.to(a.device)).cpu()
                 for xx,pp,yy in zip(x.split(64),ys.split(64),y.split(64),strict=True)])
            if not torch.isfinite(loss).all(): raise ValueError("nonfinite history loss")
            out[str(k)]=torch.zeros(len(first),dtype=torch.double).scatter_add_(0,xs,loss.double()).tolist()
        w.write(path/'history.json',out)
        print(path,len(y), {k:round(sum(t)/len(y),6) for k,t in out.items() if isinstance(t,list)},flush=True)
if __name__=='__main__': main()
