"""Exhaustive first-slot mode and stochastic decoding, both from native marginals."""
from types import SimpleNamespace
import argparse,torch
from pathlib import Path
import run_qcenn_v890_quantum as w
from evaluate import restore

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("runs", type=Path, nargs='+')
    parser.add_argument("--tokens", type=int, default=32)
    a=parser.parse_args()
    _,data,_=w.cache_load(a.cache,True)
    prompts=w.read(a.cache/"test-prompts.json")
    d=data['test']
    first=w.first_blocks(d)
    x,p,y=w.corrupt(d,torch.stack([first,torch.zeros_like(first)],dim=1),'ar',torch.Generator())
    for path in a.runs:
        m,tok,r=restore(path,'cpu')
        if w.sha(a.cache/'cache.json')!=r['cache_sha256']: raise ValueError("Cache mismatch")
        prob=torch.stack([m.full(z[None]) for z in m.encode(x,p)])
        tv=(prob-prob.roll(1,0)).abs().sum(1)*.5
        audit=[]
        for i,(prompt,ref) in enumerate(prompts):
            opts=SimpleNamespace(engine='sample',beam=16,new_tokens=a.tokens,rounds=4,refine=0,seed=12345+i,schedule='random')
            g=w.generate(m,tok,prompt,opts,r['mode'])
            ids=g['output_ids']
            gold=tok.encode(ref,add_special_tokens=False)
            audit.append(dict(index=i,mode=int(prob[i].argmax()),peak=float(prob[i].max()),tv=float(tv[i]),
                exact=ids==gold and g['finish']=='eos',eos=g['finish']=='eos',ids=ids,f1=w.reference_f1(ids,gold),
                **w.sentence_metrics(g['text'],ids,w.prompt_ids(tok,prompt))))
        out=dict(checkpoint_sha256=r['checkpoint_sha256'],rows=audit)
        w.write(path/'sampling.json',out)
        print(path,len(audit),sum(i['mode']==28 for i in audit),float(tv.mean()),flush=True)
if __name__=='__main__': main()
