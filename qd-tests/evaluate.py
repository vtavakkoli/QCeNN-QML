"""Evaluate without reading any test examples during model selection."""
import argparse, json, time, sys
from pathlib import Path
from types import SimpleNamespace
import torch
import pyarrow.parquet as pq
import run_qcenn_v890_quantum as w
from control import StochasticMemory

SHA = "3ee89cd6a2ab912afd5d01e98867b46a67d9ec7a9eca0910e5e4c3cdd4cc1925"


def restore(run, device):
    old = w.architecture
    if w.read(run / 'training.json')['version'] == 'v890-paper-dephased':
        w.architecture = lambda _: StochasticMemory
    try:
        return w.restore(run, device)
    finally:
        w.architecture = old


def windows(path, tok, context, block, n):
    if w.sha(path) != SHA:
        raise RuntimeError("Unexpected WikiText-2 test revision")
    raw = "\n".join(pq.read_table(path, columns=['text'])['text'].to_pylist())
    ids = tok.encode(raw, add_special_tokens=False)
    if n == 0:
        n = len(ids) // (context + block)
    chunks = torch.tensor(ids[:n*(context+block)]).view(n, context+block)
    return dict(prompt=chunks[:, :context], answer=chunks[:, context:], source=torch.arange(n))


def evaluate_loss(d, m, uni, batch, kind, device):
    ix = w.target_index(d)
    source = d["source"][ix[:, 0]]
    args = dict(full_mask_fraction=1., causal_fraction=0.) if kind == 'full' else {}
    ids, pos, y = w.corrupt(d, ix, 'ar' if kind == 'ar' else 'diffusion',
                            torch.Generator().manual_seed(88771), **args)
    counts = torch.bincount(source)
    def aggregate(loss):
        if not torch.isfinite(loss).all() or (counts <= 0).any():
            raise ValueError("Invalid losses")
        return torch.zeros_like(counts, dtype=torch.double).scatter_add_(0, source, loss.double()).tolist()
    losses = [-m(x.to(device), p.to(device), t.to(device)).cpu() for x,p,t in
              zip(ids.split(batch), pos.split(batch), y.split(batch), strict=True)]
    return dict(counts=counts.tolist(), sums=aggregate(torch.cat(losses)), unigram=aggregate(-uni[y].log()))


@torch.no_grad()
def diagnostic(m, data, n=8):
    from qcenn_qml.quantum_diffusion_v870 import QuantumDiffusion87
    ix = w.target_index(data)
    idx = torch.tensor([int((data['source'][ix[:,0]] == i).nonzero()[0,0]) for i in range(n)])
    x,p,y = w.corrupt(data, ix[idx], 'ar', torch.Generator())
    m = m.cpu().double().bind()
    out = []
    for j in range(len(x)):
        s = m.encode(x[j:j+1],p[j:j+1])
        prob = m.full(s)
        a = torch.linalg.svdvals(prob.reshape(192,256))
        rel = lambda k: float(a[k:].norm()/a.norm())
        row = dict(rank=int((a>a[0]*1.e-10).sum()), tail2=rel(2), tail32=rel(32),
                   norm_error=float(abs(prob.sum()-1)), minimum=float(prob.min()))
        if row["norm_error"]>1e-10 or rel(32 if m.linked else 2)>1e-10:
            raise RuntimeError(row)
        out.append(row)
    result = dict(queries=out, params=sum(t.numel() for t in m.parameters() if t.requires_grad), embedding=list(m.embedding.shape))
    if not isinstance(m,StochasticMemory):
        qc = m.circuit(x[:1], p[:1], False)
        result["abstract"] = dict(depth=qc.depth(), counts=dict(qc.count_ops()), width=qc.num_qubits)
        flat = QuantumDiffusion87.compile(qc)
        result["compiled"] = dict(depth=flat.depth(), counts=dict(flat.count_ops()), width=flat.num_qubits)
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('wiki',type=Path)
    parser.add_argument('runs',type=Path,nargs='+')
    parser.add_argument('--windows',type=int,default=128,help="0 selects every complete nonoverlapping window")
    parser.add_argument('--prompts',type=int,default=128)
    parser.add_argument('--tokens',type=int,default=32)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--batch',type=int,default=64)
    parser.add_argument('--refine',type=int,default=0)
    a = parser.parse_args()
    meta,data,_ = w.cache_load(a.cache,True)
    targets = data['train']['answer']
    cnt = torch.bincount(targets[targets>=0],minlength=meta['vocab']).double()+.1
    uni = cnt/cnt.sum()
    prompts = w.read(a.cache/"test-prompts.json")[:a.prompts]
    if len(prompts)!=a.prompts:
        raise ValueError("insufficient test prompts")
    for run in a.runs:
        m,tok,r = restore(run,a.device)
        if r['cache_sha256'] != w.sha(a.cache/'cache.json'):
            raise RuntimeError("cache mismatch")
        wiki = windows(a.wiki,tok,m.context,m.block,a.windows)
        out = dict(sha=r['checkpoint_sha256'], wiki_sha=SHA, mode=r['mode'], version=r['version'],
                   config=r['config'],tokens=a.tokens,refine=a.refine)
        for k in ('ar','full','mixed','wiki'):
            obj = evaluate_loss(wiki if k=='wiki' else data['test'],m,uni,a.batch,'ar' if k=='wiki' else k,a.device)
            out[k] = obj
            print(run,k,sum(obj['sums'])/sum(obj['counts']),flush=True)
        start = time.monotonic()
        out['gen'] = []
        outputs = []
        for i,(prompt,ref) in enumerate(prompts):
            opts = SimpleNamespace(engine='beam',beam=16,new_tokens=a.tokens,rounds=4,refine=a.refine,
                                   seed=12345+i,schedule='random')
            x = w.generate(m,tok,prompt,opts,r['mode'])
            ids = x['output_ids']
            gold = tok.encode(ref,add_special_tokens=False)
            out['gen'].append(dict(f1=w.reference_f1(ids,gold),eos=x['finish']=='eos',
                                   exact=ids==gold and x['finish']=='eos',calls=x['quantum_calls'],
                                   **w.sentence_metrics(x['text'],ids,w.prompt_ids(tok,prompt))))
            outputs.append(dict(index=i,generated=x['text'],ids=ids))
        out['elapsed'] = time.monotonic()-start
        out['diag'] = diagnostic(m,data['test'])
        w.write(run/'predictions.json',outputs)
        w.write(run/'analysis.json',out)
        print(run,'finished',out['elapsed'],flush=True)


if __name__ == '__main__':
    main()
