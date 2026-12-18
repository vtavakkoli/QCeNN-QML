#!/usr/bin/env python3
"""Bounded CPU-only recovery of QCeNN V6.3.5; Linux/Python 3.10+."""
import argparse
import ast
import concurrent.futures as cf
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import threading
import traceback

MODES = ('strict', 'stream', 'long_prefix')
VERSION = '6.3.6-recovery.1'
CANCEL = threading.Event()

def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(f.read()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

def dump(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + f'.{os.getpid()}.tmp')
    with t.open('w') as f:
        json.dump(obj, f, indent=2, allow_nan=False, default=str); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(t, p)

def log(*v): print(time.strftime('%Y-%m-%d %H:%M:%S'), *v, flush=True)

def old_module(path):
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(path.parent.parent / 'src'))
    spec = importlib.util.spec_from_file_location('qcenn_v635_reuse', path)
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m

def default_seed(path):
    vals = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call) and any(isinstance(v, ast.Constant) and v.value == '--seed' for v in node.args):
            for k in node.keywords:
                if k.arg == 'default' and isinstance(k.value, ast.Constant) and type(k.value.value) is int:
                    vals.add(k.value.value)
    if len(vals) != 1: raise ValueError(f'Cannot infer original --seed uniquely ({vals}); supply --seed explicitly')
    return vals.pop()

def terminal(qc):
    names = [x.operation.name for x in qc.data]
    return ('measure' in names and all(x in ('measure','barrier') for x in names[names.index('measure'):])
            and not any(x in ('reset','initialize','if_else','while_loop','for_loop','switch_case') for x in names))

def worker(a):
    # Affinity/environment established before importing numerical libraries.
    cpus = {int(x) for x in a.cpu_list.split(',')}; os.sched_setaffinity(0, cpus)
    import numpy as np
    import torch
    import qiskit
    import qiskit_aer
    from qiskit import qpy
    from qiskit_aer import AerSimulator
    torch.set_num_threads(min(a.threads, 4)); torch.set_num_interop_threads(1)
    old = old_module(a.source)
    manifest = read(a.out/'run-config.json')
    if sha(a.source) != manifest['source_sha256']: raise RuntimeError('Source changed')
    selpath = a.old_root/'selection'/'selection.json'
    if sha(selpath) != manifest['selection_sha256']: raise RuntimeError('Selection changed')
    meta,data = old.load(a.old_root/'data'); sel = old.read(selpath)
    if meta['data_sha256'] != manifest['data_sha256']: raise RuntimeError('Dataset changed')
    model,_ = old.get_model(sel['models']['quantum'],meta,'cpu',sel['hashes']['quantum'])
    i, mode = a.index, a.mode
    out = a.out/'tasks'/f'{i:03d}-{mode}'; out.mkdir(parents=True, exist_ok=True)
    full = data['test'][i,:meta['context']].tolist(); short = full[-min(a.prefix,meta['context']):]
    steps,x,circuit_mode = {'strict':(min(3,a.aer_bytes),short,'strict'),
                           'stream':(a.aer_bytes,short,'stream'),
                           'long_prefix':(1,full,'strict')}[mode]
    log('BUILD',i,mode,'prefix',len(x),'steps',steps)
    qc = model.circuit(x,steps,circuit_mode,max_gates=a.max_gates)
    resources = old.audit(qc,model.cfg,steps,circuit_mode)
    if qc.num_qubits > 32: raise RuntimeError('Qubit limit exceeded')
    k,V = model.cfg.bits,model.cfg.vocab
    if qc.num_clbits != k*steps: raise RuntimeError('Unexpected classical register width')
    qpath=out/'circuit.qpy'; tmp=out/'circuit.qpy.tmp'
    with tmp.open('wb') as f: qpy.dump(qc,f)
    os.replace(tmp,qpath)
    is_terminal=terminal(qc); raw_gib=16*2**qc.num_qubits/2**30
    log('CIRCUIT',i,mode,'qubits',qc.num_qubits,'gates',qc.size(),'depth',qc.depth(),'terminal',is_terminal,'raw_GiB',raw_gib)
    method=a.method
    options=dict(method=method,device='CPU',precision='double',max_parallel_threads=a.threads,
                 max_parallel_experiments=1,max_parallel_shots=1,max_memory_mb=a.worker_memory_gib*1024)
    if method=='statevector':
        if raw_gib*2 > a.worker_memory_gib: raise RuntimeError('Insufficient memory headroom for statevector')
        options.update(statevector_parallel_threshold=14,fusion_enable=True)
    else:
        options.update(matrix_product_state_truncation_threshold=1e-16,
                       mps_sample_measure_algorithm='mps_apply_measure')
    # Same circuit, same shots and seeds as V6.3.5; no approximate fallback.
    provenance={'config_sha256':sha(a.out/'run-config.json'),'index':i,'mode':mode,
                'selection_sha256':manifest['selection_sha256'],'source_sha256':manifest['source_sha256'],
                'qiskit_version':qiskit.__version__,'aer_version':qiskit_aer.__version__}
    log('SIM_START',i,mode,method,'shots',a.shots)
    t=time.monotonic(); res=AerSimulator(**options).run(qc,shots=a.shots,seed_simulator=a.seed+i).result()
    if not res.success: raise RuntimeError(str(res.status))
    counts={str(key):int(n) for key,n in res.get_counts().items()}
    if sum(counts.values()) != a.shots: raise RuntimeError('Shot accounting')
    sim_seconds=time.monotonic()-t; md=res.results[0].metadata
    if method=='statevector' and is_terminal and md.get('measure_sampling') is not True:
        log('WARNING: terminal measurement sampling not confirmed by Aer metadata')
    dump(out/'simulation.json',dict(provenance=provenance,counts=counts,seconds=sim_seconds,
        metadata=md,options=options,terminal_measurements=is_terminal,circuit_sha256=sha(qpath)))
    log('SIM_COMPLETE',i,mode,round(sim_seconds,2),'sampling',md.get('measure_sampling'),'REFERENCE_START')
    seq=[]
    for key,n in counts.items():
        code=int(key.replace(' ',''),2); values=[(code>>(k*j))&(V-1) for j in range(steps)]
        seq.extend([values]*n)
    seq=np.asarray(seq)
    with torch.no_grad():
        p=model.first(old.tensor([x],'cpu'))[0].numpy()
        ref=model.generate(old.tensor([x],'cpu').expand(512,-1),steps,a.seed+i+100000).numpy()
    empirical=np.bincount(seq[:,0],minlength=V)/a.shots
    group=V//4; coarse=[]; pairs=[]
    for j in range(steps):
        f=np.bincount(seq[:,j]//group,minlength=4)/a.shots
        g=np.bincount(ref[:,j]//group,minlength=4)/len(ref)
        coarse.append(float(abs(f-g).sum()/2))
        if j:
            f=np.bincount((seq[:,j-1]//group)*4+seq[:,j]//group,minlength=16)/a.shots
            g=np.bincount((ref[:,j-1]//group)*4+ref[:,j]//group,minlength=16)/len(ref)
            pairs.append(float(abs(f-g).sum()/2))
    row=dict(index=i,mode=mode,prefix_bytes=len(x),steps=steps,shots=a.shots,resources=resources,
             counts=counts,seconds=time.monotonic()-t,first_marginal_tv=float(abs(empirical-p).sum()/2),
             coarse_position_tv=coarse,coarse_adjacent_pair_tv=pairs,trajectory_reference_samples=len(ref))
    dump(out/'measurement.json',dict(provenance=provenance,row=row))
    log('AER_COMPLETE',i,mode,'seconds',round(row['seconds'],2))

def kill_group(proc):
    for sig,grace in ((signal.SIGTERM,3),(signal.SIGKILL,5)):
        if proc.poll() is not None: return True
        try: os.killpg(proc.pid,sig)
        except ProcessLookupError: pass
        try: proc.wait(timeout=grace); return True
        except subprocess.TimeoutExpired: pass
    return proc.poll() is not None

def supervised(cmd, logfile, timeout, deadline, env, heartbeat=30):
    stop=min(time.monotonic()+timeout,deadline)
    if CANCEL.is_set(): return 'CANCELLED',None
    if time.monotonic()>=stop: return 'DEADLINE',None
    logfile.parent.mkdir(parents=True,exist_ok=True)
    with logfile.open('a',buffering=1) as f:
        f.write(f'\n=== attempt {time.ctime()} ===\n'); f.flush()
        proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        started=time.monotonic(); beat=started+heartbeat
        try:
            while proc.poll() is None:
                now=time.monotonic()
                if CANCEL.is_set(): return ('CANCELLED' if kill_group(proc) else 'UNREAPED'),proc.returncode
                if now>=stop:
                    return ('TIMEOUT' if kill_group(proc) else 'UNREAPED'),proc.returncode
                if now>=beat:
                    log('HEARTBEAT',logfile.parent.name,logfile.name,'pid',proc.pid,'elapsed',int(now-started),'remaining',int(stop-now)); beat=now+heartbeat
                time.sleep(min(.5,max(0,stop-now)))
            return ('EXITED' if proc.returncode==0 else 'FAILED'),proc.returncode
        except BaseException:
            kill_group(proc); raise

def worker_cmd(a,i,mode,cpus):
    return [sys.executable,'-u',str(Path(__file__).resolve()),'worker','--source',str(a.source),'--old-root',str(a.old_root),'--out',str(a.out),
            '--index',str(i),'--mode',mode,'--cpu-list',','.join(map(str,cpus)),'--threads',str(a.threads),
            '--worker-memory-gib',str(a.worker_memory_gib),'--method',a.method,'--prefix',str(a.prefix),
            '--aer-bytes',str(a.aer_bytes),'--shots',str(a.shots),'--seed',str(a.seed),'--max-gates',str(a.max_gates)]

def completed(a,i,mode):
    p=a.out/'tasks'/f'{i:03d}-{mode}'/'measurement.json'
    if not p.exists(): return None
    obj=read(p); r=obj['row']; prov=obj['provenance']
    if (prov['config_sha256']!=sha(a.out/'run-config.json') or r['index']!=i or r['mode']!=mode or
        r['shots']!=a.shots or sum(r['counts'].values())!=a.shots): raise RuntimeError(f'Invalid checkpoint: {p}')
    return r

def aggregate_child(a):
    # Run the existing CLI with only the known spelling correction if needed.
    src=a.source.read_text(); corrected=src.replace('a.aershots','a.aer_shots')
    log('AGGREGATE_SOURCE_FIX',src!=corrected)
    sys.path.insert(0,str(a.source.parent)); sys.path.insert(0,str(a.source.parent.parent/'src'))
    sys.argv=[str(a.source),*a.aggregate_args]
    g=vars(sys.modules['__main__']); g.update(__file__=str(a.source),__package__=None)
    exec(compile(corrected,str(a.source),'exec'),g)

def memory_available_gib():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'): return int(line.split()[1])/2**20
    return 0

def parent(a):
    a.source=a.source.resolve(); a.old_root=a.old_root.resolve(); a.out=a.out.resolve()
    if a.old_root==a.out or a.old_root in a.out.parents: raise ValueError('Use a separate output tree')
    if min(a.workers,a.threads,a.worker_memory_gib,a.memory_budget_gib,a.timeout,a.total_timeout,a.aggregate_timeout)<1: raise ValueError('Positive resource and time limits required')
    if a.workers*a.worker_memory_gib>a.memory_budget_gib: raise ValueError('Worker memory exceeds declared job budget')
    if a.workers*a.worker_memory_gib>memory_available_gib(): raise ValueError('Insufficient node MemAvailable')
    cpus=sorted(os.sched_getaffinity(0))
    if a.workers*a.threads>len(cpus): raise ValueError('CPU affinity budget exceeded')
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'.recovery.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return run_locked(a,cpus)

def run_locked(a,cpus):
    old_report=read(a.old_root/'pipeline-report.json'); cfg=old_report['configuration']
    if old_report['status']=='RUNNING':
        raise RuntimeError('Old run still marked RUNNING. Stop it cleanly and verify no workers remain before recovery.')
    a.prefix=int(cfg['aer_prefix']); a.aer_bytes=int(cfg['aer_bytes']); a.shots=int(cfg['aer_shots']); n=int(cfg['aer_contexts'])
    if n<1 or a.shots<1 or a.aer_bytes<1: raise ValueError('Invalid original configuration')
    if a.seed is None: a.seed=default_seed(a.source)
    selpath=a.old_root/'selection'/'selection.json'; selhash=sha(selpath)
    manifest=read(a.old_root/'data'/'manifest.json'); datahash=manifest['data_sha256']
    groots=[a.old_root/f'gpu-eval-{i}' for i in range(int(cfg['gpus']))]
    for p in groots:
        r=read(p/'report.json')
        if r['status']!='COMPLETE' or r['selection_sha256']!=selhash or r['data_sha256']!=datahash: raise RuntimeError(f'GPU shard provenance: {p}')
        for name in ('predictions.npz','probes.json','generated.json'):
            if not (p/name).is_file(): raise FileNotFoundError(p/name)
            if sha(p/name)!=r[Path(name).stem+'_sha256']: raise RuntimeError(f'GPU artifact hash mismatch: {p/name}')
    if n>int(cfg['test_examples']): raise ValueError('Context count exceeds configured test set')
    spec=dict(version=VERSION,source=str(a.source),source_sha256=sha(a.source),selection_sha256=selhash,data_sha256=datahash,
              old_root=str(a.old_root),method=a.method,shots=a.shots,seed=a.seed,prefix=a.prefix,aer_bytes=a.aer_bytes,
              contexts=n,max_gates=a.max_gates,precision='double',recovery_script_sha256=sha(Path(__file__)))
    config=a.out/'run-config.json'
    if config.exists() and read(config)!=spec: raise RuntimeError('Recovery configuration mismatch; choose a different --out')
    if not config.exists(): dump(config,spec)
    tasks=[(i,m) for i in range(n) for m in MODES]; deadline=time.monotonic()+a.total_timeout
    results={}; env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS=str(a.threads))
    def status(state):
        dump(a.out/'recovery-report.json',dict(version=VERSION,status=state,completed=sum(v=='COMPLETE' for v in results.values()),
             expected=len(tasks),tasks={f'{i:03d}-{m}':results.get((i,m),'PENDING') for i,m in tasks},
             run_config=spec,limits=dict(per_task_seconds=a.timeout,total_seconds=a.total_timeout,workers=a.workers,threads=a.threads)))
    def execute(task,slot):
        i,m=task
        if completed(a,i,m) is not None: return 'COMPLETE'
        d=a.out/'tasks'/f'{i:03d}-{m}'; log('TASK_START',i,m)
        try:
            st,rc=supervised(worker_cmd(a,i,m,cpus[slot*a.threads:(slot+1)*a.threads]),d/'worker.log',a.timeout,deadline,env)
        except Exception:
            traceback.print_exc(); return 'ERROR'
        log('TASK_END',i,m,st,rc)
        if st=='EXITED':
            if completed(a,i,m) is None: return 'NO_CHECKPOINT'
            return 'COMPLETE'
        return st
    for task in tasks:
        if completed(a,*task) is not None: results[task]='COMPLETE'
    status('RUNNING')
    # Pilot is an actual full-shot strict task, never an extra reduced-quality experiment.
    pilot=tasks[0]
    if pilot not in results:
        results[pilot]=execute(pilot,0); status('RUNNING')
        if results[pilot]!='COMPLETE': status('CANCELLED' if CANCEL.is_set() else 'PILOT_FAILED'); return 3
    if a.pilot_only: status('PILOT_COMPLETE'); return 0
    pending=[t for t in tasks if t not in results]
    # Fixed disjoint affinity slot per active task. Stop submitting on first failure by default.
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        active={}; slots=list(range(a.workers)); stop=False
        while active or (pending and not stop and not CANCEL.is_set() and time.monotonic()<deadline):
            while slots and pending and not stop and not CANCEL.is_set() and time.monotonic()<deadline:
                slot=slots.pop(); task=pending.pop(0); active[pool.submit(execute,task,slot)]=(task,slot)
            if not active: break
            done,_=cf.wait(active,return_when=cf.FIRST_COMPLETED)
            for f in done:
                task,slot=active.pop(f); slots.append(slot)
                try: results[task]=f.result()
                except Exception: traceback.print_exc(); results[task]='ERROR'
                if results[task]=='UNREAPED' or (results[task]!='COMPLETE' and not a.continue_on_error): stop=True
            status('RUNNING')
    if CANCEL.is_set(): status('CANCELLED'); return 3
    if any(results.get(t)!='COMPLETE' for t in tasks): status('INCOMPLETE'); return 3
    aroots=[]
    for i in range(n):
        root=a.out/f'aer-eval-{i}'; root.mkdir(exist_ok=True)
        rows=[completed(a,i,m) for m in MODES]; dump(root/'measurements.json',rows)
        dump(root/'report.json',dict(status='COMPLETE',data_sha256=datahash,selection_sha256=selhash,
                                     measurements_sha256=sha(root/'measurements.json'))); aroots.append(root)
    # Unique aggregation target per attempt: original fresh() must never overwrite prior files.
    final=a.out/'final'
    if final.exists(): final=a.out/f'final-{time.time_ns()}'
    args=['aggregate','--data',str(a.old_root/'data'),'--selection',str(selpath),'--output-dir',str(final),
          '--gpu-roots',*map(str,groots),'--aer-roots',*map(str,aroots),'--probe-contexts',str(cfg['probe_contexts']),
          '--generation-contexts',str(cfg['generation_contexts']),'--generate-bytes',str(cfg['generate_bytes']),
          '--aer-contexts',str(n),'--aer-shots',str(a.shots)]
    status('AGGREGATING')
    try:
        st,rc=supervised([sys.executable,'-u',str(Path(__file__).resolve()),'aggregate-child','--source',str(a.source),'--',*args],
                         a.out/'aggregate.log',a.aggregate_timeout,deadline,env)
    except Exception:
        traceback.print_exc(); status('AGGREGATE_FAILED'); return 4
    if rc not in (0,2) or st not in ('EXITED','FAILED') or not (final/'report.json').is_file(): status('AGGREGATE_FAILED'); return 4
    final_report=read(final/'report.json'); quality=final_report.get('status','UNKNOWN')
    status('COMPLETE' if quality=='QUALITY_PASS' else 'QUALITY_NOT_PASSED')
    r=read(a.out/'recovery-report.json'); r.update(final_report=str(final/'report.json'),original_quality_status=quality); dump(a.out/'recovery-report.json',r)
    return 0 if quality=='QUALITY_PASS' else 2

def parser():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('run'); q.add_argument('--source',type=Path,default=Path('scripts/run_qcenn32_v635.py')); q.add_argument('--old-root',type=Path,default=Path('results/qcenn32-v635-full')); q.add_argument('--out',type=Path,default=Path('results/qcenn32-v636-recovery'))
    q.add_argument('--workers',type=int,default=2); q.add_argument('--threads',type=int,default=32); q.add_argument('--worker-memory-gib',type=int,default=128); q.add_argument('--memory-budget-gib',type=int,required=True)
    q.add_argument('--timeout',type=int,default=1800); q.add_argument('--total-timeout',type=int,default=7200); q.add_argument('--aggregate-timeout',type=int,default=600)
    q.add_argument('--method',choices=('statevector','matrix_product_state'),default='statevector'); q.add_argument('--seed',type=int); q.add_argument('--max-gates',type=int,default=4000000); q.add_argument('--pilot-only',action='store_true'); q.add_argument('--continue-on-error',action='store_true')
    q=sub.add_parser('worker'); q.add_argument('--source',type=Path,required=True); q.add_argument('--old-root',type=Path,required=True); q.add_argument('--out',type=Path,required=True); q.add_argument('--index',type=int,required=True); q.add_argument('--mode',choices=MODES,required=True); q.add_argument('--cpu-list',required=True); q.add_argument('--method',required=True)
    for x in ('threads','worker-memory-gib','prefix','aer-bytes','shots','seed','max-gates'): q.add_argument('--'+x,type=int,required=True)
    q=sub.add_parser('aggregate-child'); q.add_argument('--source',type=Path,required=True); q.add_argument('aggregate_args',nargs=argparse.REMAINDER)
    return p

if __name__=='__main__':
    a=parser().parse_args()
    if a.action=='worker': worker(a)
    elif a.action=='aggregate-child':
        if a.aggregate_args[:1]==['--']: a.aggregate_args=a.aggregate_args[1:]
        aggregate_child(a)
    else:
        for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,lambda *_: CANCEL.set())
        sys.exit(parent(a))
