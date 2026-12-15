#!/usr/bin/env python3
"""Check V8.9 Linked seed 890. Run from the QCeNN-QML root on an allocated node."""
import argparse, hashlib, json, os, sys, tempfile, time
from pathlib import Path

CHECKPOINT = "aa051d527d8d8b702e3284186b9f96a893626529d14651da36f01a2cc0d8ff5c"
PROMPT = "Explain quantum computing in simple words."
SHOTS = 512
SEED = 12345
GIB = 1024**3

def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)

def memory_limits():
    # Best-effort Linux checks. Only the scheduler can confirm the allocation.
    known = {}
    mem = Path("/proc/meminfo")
    if mem.exists():
        for line in mem.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                known["MemAvailable"] = int(line.split()[1])*1024
    root = Path("/sys/fs/cgroup")
    points = [root, root/"memory"]
    if Path("/proc/self/cgroup").exists():
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, kind, name = line.split(":",2)
            if kind and "memory" not in kind.split(","):
                continue
            p = (root if not kind else root/"memory")/name.lstrip("/")
            if ".." in p.parts:
                continue
            while p != root and root in p.parents:
                points.append(p)
                p = p.parent
    for p in set(points):
        for lim, used in (("memory.max","memory.current"),("memory.limit_in_bytes","memory.usage_in_bytes")):
            try:
                free = int((p/lim).read_text())-int((p/used).read_text())
            except (OSError,ValueError):
                continue
            known["cgroup"] = min(free, known.get("cgroup",free))
    if os.getenv("SLURM_MEM_PER_NODE","").isdigit():
        known["SLURM per-node budget"] = int(os.environ["SLURM_MEM_PER_NODE"])*1024**2
    if os.getenv("SLURM_MEM_PER_CPU","").isdigit() and os.getenv("SLURM_CPUS_PER_TASK","").isdigit():
        known["SLURM task budget"] = int(os.environ["SLURM_MEM_PER_CPU"])*int(os.environ["SLURM_CPUS_PER_TASK"])*1024**2
    return known

def simulate(qc,output,threads,seed):
    from qiskit import ClassicalRegister
    from qiskit_aer import AerSimulator
    from qiskit import transpile
    import numpy as np
    if qc.num_clbits or len(set(output))!=16 or len(output)!=16:
        raise ValueError("Expected 16 different output wires and no classical bits")
    start = time.monotonic()
    q = transpile(qc,basis_gates=["ry","cx"],optimization_level=0,num_processes=1)
    if q.num_qubits!=qc.num_qubits:
        raise RuntimeError("Unexpected width after compilation")
    meta = dict(logical_qubits=q.num_qubits, depth_before_measurement=q.depth(),
                gates_before_measurement=dict(q.count_ops()), output_msb_first=list(output))
    # Register lists in the model are MSB first. Aer uses qarg zero as LSB.
    wires = list(reversed(output))
    q.save_probabilities(wires,label="native")
    q.add_register(ClassicalRegister(16,"token"))
    q.measure(wires,list(range(16)))
    opts = dict(device="CPU",method="statevector",precision="double",
                max_parallel_threads=threads,max_parallel_shots=1,max_parallel_experiments=1,
                statevector_parallel_threshold=14, max_memory_mb=98304,zero_threshold=0.0)
    sim = AerSimulator(**opts)
    meta.update(options=opts,compile_seconds=time.monotonic()-start)
    print("AER_START",meta,flush=True)
    start = time.monotonic()
    res = sim.run(q,shots=SHOTS,seed_simulator=seed).result()
    if not res.success:
        raise RuntimeError(str(res.status))
    meta["simulation_seconds"] = time.monotonic()-start
    md = res.results[0].metadata
    meta["backend"] = {k:md.get(k) for k in ("method","device","measure_sampling","parallel_shots","parallel_state_update","required_memory_mb")}
    if md.get("method")!="statevector":
        raise RuntimeError("Unexpected simulation method")
    obs = np.asarray(res.data(0)["native"],dtype=np.float64)
    raw = {int(k):int(v) for k,v in res.get_counts(0).int_outcomes().items()}
    if obs.shape!=(65536,) or not np.isfinite(obs).all() or obs.min() < -1e-14:
        raise ValueError("Invalid output probabilities")
    if sum(raw.values()) != SHOTS or any(k<0 or k>=65536 for k in raw):
        raise ValueError("Unexpected count register")
    return obs,raw,meta

def compare(obs,ref,raw):
    import numpy as np
    if ref.shape!=(65536,) or not np.isfinite(ref).all() or abs(1-ref.sum())>1e-9 or ref.min() < -1e-14 or np.any(ref[49152:]):
        raise ValueError("Reference must be a normalized zero-padded native law")
    full = dict(tv=float(abs(obs-ref).sum()/2),invalid=float(abs(obs[49152:]).sum()),
                normalization=float(abs(obs.sum()-1)))
    invalid = sum(v for k,v in raw.items() if k>=49152)
    empirical = np.zeros_like(ref)
    for k,v in raw.items():
        empirical[k] = v/SHOTS
    digit_tv = []
    for j in range(4):
        axes = tuple(i for i in range(4) if i!=j)
        digit_tv.append(float(abs((empirical-ref).reshape([16]*4).sum(axis=axes)).sum()/2))
    bound = float(2*np.sqrt(16/SHOTS))
    passed = max(full.values())<1.e-6 and invalid==0 and max(digit_tv)<=bound
    return dict(agreement=passed,full=full,full_tolerance=1.e-6,invalid_shots=invalid,
                marginal_tv=digit_tv,digit_threshold=bound,shots=SHOTS,raw_code_counts=raw)

def smoke(threads):
    import numpy as np
    from qiskit import QuantumCircuit
    # Deliberately non-monotone measurement order, including a hidden entangled qubit.
    wires = [4,5,6,7,0,1,2,3,12,13,14,15,8,9,10,11]
    q = QuantumCircuit(17)
    q.ry(np.pi/3,16)
    q.cx(16,wires[0])
    q.cx(wires[0],wires[9])
    q.ry(np.pi,wires[15])
    ref = np.zeros(65536)
    ref[1],ref[0x8041] = .75,.25
    obs,raw,_ = simulate(q,wires,threads,SEED)
    result = compare(obs,ref,raw)
    if not result["agreement"] or result["full"]["tv"]>1e-12 or not set(raw)<={1,0x8041}:
        raise RuntimeError(result)
    if compare(obs[::-1],ref,raw)["agreement"] or compare(obs,ref,{65535:SHOTS})["agreement"]:
        raise RuntimeError("Failure detection broken")
    print("SMOKE_PASSED 17 wires, 512 shots. No trained checkpoint used.",flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads",type=int,default=32)
    parser.add_argument("--smoke",action="store_true",help="17-wire backend test only")
    args = parser.parse_args()
    max_threads = len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count() or 1
    if os.environ.get("SLURM_CPUS_PER_TASK","").isdigit():
        max_threads = min(max_threads,int(os.environ["SLURM_CPUS_PER_TASK"]))
    if not 1<=args.threads<=max_threads:
        parser.error(f"Choose between 1 and {max_threads} threads within the allocation")
    os.environ.update(OMP_NUM_THREADS=str(args.threads),MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1")
    if args.smoke:
        return smoke(args.threads)
    root = Path.cwd()
    run = root/"results/qdiffusion-final/kd0/linked-890"
    if not (root/"scripts/run_qcenn_v890_quantum.py").is_file() or not (run/"candidate.pt").is_file():
        parser.error("Run from the existing QCeNN-QML root with the fitted Linked seed 890")
    limits = memory_limits()
    print("Memory checks (GiB)",{k:round(v/GIB,2) for k,v in limits.items()},flush=True)
    if not limits or min(limits.values()) < 96*GIB:
        parser.error("Need 96 GiB headroom for this CPU test. Request 128 GiB or more.")
    sys.path[:0] = [str(root/x) for x in ("src","scripts","examples","qd-tests")]
    import torch, numpy as np, qiskit, qiskit_aer
    import run_qcenn_v890_quantum as w
    from qcenn_qml.quantum_diffusion_v890 import REGISTERS
    torch.set_num_threads(1)
    out = Path(tempfile.mkdtemp(prefix="linked-statevector-",dir=root/"results"))
    print("RESULTS",out,flush=True)
    status = out/"status.json"
    write(status,dict(status="STARTED"))
    try:
        with torch.no_grad():
            m,tok,r = w.restore(run,"cpu")
            if r["checkpoint_sha256"]!=CHECKPOINT or not m.linked or m.qubits!=32 or m.vocab!=49152:
                raise RuntimeError("Unexpected checkpoint or configuration for the paper")
            m = m.double().bind()
            x,p = w.fixed_inputs(w.prompt_ids(tok,PROMPT),[w.MASK]*m.block,[0],m.context)
            qc = m.circuit(x,p,False)
            ref = np.pad(m.full(m.encode(x,p)).cpu().numpy(),(0,16384))
        if qc.num_qubits!=32:
            raise RuntimeError("Unexpected circuit width")
        obs,raw,meta = simulate(qc,REGISTERS["output"],args.threads,SEED)
        result = compare(obs,ref,raw)
        np.savez_compressed(out/"marginals.npz",aer=obs,analytical=ref)
        report = dict(**result,**meta,checkpoint_sha256=CHECKPOINT,seed=SEED,prompt=PROMPT,
                      full_circuit_executed=True,physical_qpu=False,qiskit=qiskit.__version__,
                      aer=qiskit_aer.__version__,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        report["status"] = "PASSED" if result["agreement"] else "DISAGREEMENT"
        write(out/"circuit-report.json",report)
        write(status,dict(status=report["status"],report="circuit-report.json"))
        print(json.dumps({k:v for k,v in report.items() if k!="raw_code_counts"},indent=2),flush=True)
        return 0 if result["agreement"] else 1
    except Exception as exc:
        write(status,dict(status="ERROR",error=str(exc)))
        raise

if __name__=="__main__":
    sys.exit(main())
