"""Stratified uncertainty for accuracy differences. Fixed seeds, resample item IDs."""
from pathlib import Path
import numpy as np
import json,sys

def main():
    names=['mmlu-pro','piqa','mmmlu-de','mmlu-redux-ok','ceval','supergpqa','mmlu-prox-de']
    paths=[Path(a) for a in sys.argv[1:]]
    if not paths: raise SystemExit("Supply checkpoint directories")
    rng=np.random.default_rng(128890)
    means=[]; boot=[]; flips=0
    for name in names:
        trial=[]
        reference=None
        for path in paths:
            load=lambda k:json.loads((path/k).read_text())
            f=load('fast50-'+name+'.json')
            ids=[r['item_sha256'] for r in f['rows']]
            if len(set(ids))!=50 or len(ids)!=50 or (reference and ids!=reference): raise ValueError(name)
            if f['checkpoint_sha256']!=load('training.json')['checkpoint_sha256']: raise ValueError("wrong checkpoint")
            reference=ids
            trial.append([[float(x[k+'prediction']==x['gold']) for k in ('','blind_','shuffled_','denoise_')]+
                          [1/len(x['scores'])] for x in f['rows']])
            flips+=sum(x['prediction']!=x['shuffled_prediction'] for x in f['rows'])
        avg=np.array(trial).mean(0)
        weights=rng.multinomial(50,np.ones(50)/50,size=10000)
        boot.append(weights@avg/50)
        means.append(avg.mean(0))
    point=np.mean(means,0)
    boot=np.mean(boot,0)
    print("Scores (causal, blind, shuffled, pseudo, chance)",point,"prediction flips",flips)
    for k in [1,2,4]:
        print("causal minus",['','blind','shuffled','pseudo','chance'][k],point[0]-point[k],
              np.quantile(boot[:,0]-boot[:,k],[.025,.975]))
if __name__=='__main__':main()
