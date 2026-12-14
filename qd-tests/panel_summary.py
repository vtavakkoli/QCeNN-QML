"""Audit FastEval item identity, truncation and controls without exporting prompts."""
from pathlib import Path
import json,argparse
import numpy as np
from run_qcenn_v890_quantum import read,write,TASKS,prompt_ids,sha
from run_qcenn_v650 import item_hash
from evaluate_qwen35_reference import mc_prompt
from transformers import AutoTokenizer


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path,help="Directory containing panels/")
    parser.add_argument('runs',type=Path,nargs='+')
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    tok=AutoTokenizer.from_pretrained(a.runs[0]/'tokenizer',local_files_only=True)
    context=read(a.runs[0]/'training.json')['config']['context']
    summary={}
    totals=[]
    for task in TASKS:
        panel=read(a.root/'panels'/(task+'.json'))
        items=panel['items']
        def prefix(row):return prompt_ids(tok,mc_prompt(row,letters=task!='piqa'))
        retained=0
        for i,item in enumerate(items):
            other=next(items[(i+j)%50] for j in range(1,50) if items[(i+j)%50]['question']!=item['question'])
            retained+=prefix(item)[-context:]!=prefix(dict(item,question=other['question']))[-context:]
        values=[]
        expected=[item_hash(item) for item in items]
        for run in a.runs:
            b=read(run/('fast50-'+task+'.json'))
            r=read(run/'training.json')
            if not (b['n']==len(items)==len(set(expected))==50 and r['config']['context']==context
                    and r['checkpoint_sha256']==b['checkpoint_sha256']
                    and [x['item_sha256'] for x in b['rows']]==expected):
                raise ValueError([run,task])
            rows=b['rows']
            scores=[sum(x[k+'prediction']==x['gold'] for x in rows) for k in ('','denoise_','blind_','shuffled_')]
            values.append(scores+[sum(x['prediction']!=x['shuffled_prediction'] for x in rows)])
        means=np.mean(values,axis=0)
        summary[task]=dict(by_run=values,truncated=b['truncated'],changed_prefixes=retained,chance=b['random_choice_baseline'])
        totals.append([*means[:4]/50,b['random_choice_baseline'],b['truncated'],retained,means[-1]])
        print(task,*['%.5f'%v for v in totals[-1]])
    print('macro',np.array(totals).mean(0),'sums',np.array(totals).sum(0))
    write(a.out,dict(order=['correct','pseudo_correct','blind_correct','shuffled_correct','prediction_flips'],
                     runs=[r.name for r in a.runs],panels=summary))
if __name__=='__main__':main()
