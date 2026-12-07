"""Measured reversible integer dot-tile probe, not full-model conversion.

Quantization and radix recombination are classical host work. Each signed
digit product is executed on an actual X/CX/CCX circuit and measured using
Aer MPS; native dot products are diagnostic references only.
"""
import math
import numpy as np

from .reversible_integer import compile_signed_mac,circuit


def encode_digits(x,bits,limbs):
    x=np.asarray(x,dtype=np.float64)
    if bits not in (4,5) or limbs not in (1,2) or not np.isfinite(x).all():
        raise ValueError("Invalid integer probe configuration")
    digitmax=(1<<(bits-1))-1
    radix=2*digitmax+1
    qmax=digitmax*sum(radix**i for i in range(limbs))
    scale=float(np.max(np.abs(x)))/qmax
    q=np.rint(x/scale).astype(np.int64) if scale else np.zeros(x.shape,np.int64)
    q=np.clip(q,-qmax,qmax)
    digits=[]
    for _ in range(limbs):
        d=(q+digitmax)%radix-digitmax
        digits.append(d)
        q=(q-d)//radix
    if np.any(q):
        raise RuntimeError("Digit decomposition overflow")
    return np.stack(digits,axis=0),scale,radix


def dot_tile(a,b,bits,limbs,shots=16,seed=57):
    from qiskit import QuantumCircuit,transpile
    from qiskit_aer import AerSimulator
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    if a.ndim!=1 or a.shape!=b.shape or not len(a) or len(a)>64 or shots<1:
        raise ValueError("Invalid integer probe tile")
    da,sa,radix=encode_digits(a,bits,limbs)
    db,sb,_=encode_digits(b,bits,limbs)
    p=compile_signed_mac(bits)
    if p.wires>32:
        raise RuntimeError("32-qubit limit")
    im=(1<<bits)-1
    om=(1<<p.accumulator_bits)-1
    qs=[]; tags=[]
    for i in range(limbs):
        for j in range(limbs):
            for k in range(len(a)):
                left,right=int(da[i,k]),int(db[j,k])
                initial=(left&im)|((right&im)<<bits)
                qc=QuantumCircuit(p.wires,p.wires)
                for bit in range(2*bits):
                    if initial>>bit&1:
                        qc.x(bit)
                qc.compose(circuit(p),inplace=True)
                qc.measure(range(p.wires),range(p.wires))
                qs.append(qc); tags.append((i,j,k,initial,left,right))
    native=transpile(qs,basis_gates=["x","cx","ccx"],optimization_level=0,num_processes=1)
    sim=AerSimulator(method="matrix_product_state",device="CPU",max_parallel_threads=1)
    result=sim.run(native,shots=shots,seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(str(result.status))
    accumulator=0
    audit=[]
    for idx,(i,j,k,initial,left,right) in enumerate(tags):
        counts=result.get_counts(idx)
        if sum(counts.values())!=shots or len(counts)!=1:
            raise RuntimeError("Non-deterministic integer MAC readout")
        state=int(next(iter(counts)),2)
        if state&((1<<(2*bits))-1)!=initial or state>>p.work_offset:
            raise RuntimeError("Integer MAC changed input or left dirty ancillas")
        word=(state>>p.output_offset)&om
        value=word-(1<<p.accumulator_bits) if word>>(p.accumulator_bits-1) else word
        accumulator+=value*radix**(i+j)
        audit.append({"digit_a":left,"digit_b":right,"position":k,
                      "limbs":[i,j],"counts":counts,"measured_product":value})
    measured=accumulator*sa*sb
    ref=float(np.dot(a,b))
    quantized_a=sum(da[i].astype(np.float64)*radix**i for i in range(limbs))*sa
    quantized_b=sum(db[i].astype(np.float64)*radix**i for i in range(limbs))*sb
    encoded_ref=float(np.dot(quantized_a,quantized_b))
    return {"bits":bits,"limbs":limbs,"effective_symmetric_integer_limit":
            ((1<<(bits-1))-1)*sum(radix**i for i in range(limbs)),
            "radix":radix,"scale_a":sa,"scale_b":sb,"width":len(a),
            "qubits":p.wires,"circuits":len(qs),"shots":len(qs)*shots,
            "measured":measured,"native":ref,"encoded_reference":encoded_ref,
            "quantization_error":abs(encoded_ref-ref),
            "measured_error":abs(measured-ref),
            "encoded_readout_error":abs(measured-encoded_ref),
            "cx_gates":sum(int(q.count_ops().get("cx",0)) for q in native),
            "ccx_gates":sum(int(q.count_ops().get("ccx",0)) for q in native),
            "max_depth":max(q.depth() for q in native),"audit":audit}


def run_tiles(tiles,shots,seed,max_circuits,max_shots):
    # Per tile: one single-limb and one two-limb run for each of 4 and 5 bits.
    planned=sum(10*len(t["a"]) for t in tiles)
    if not tiles or planned>max_circuits or planned*shots>max_shots:
        raise RuntimeError("Integer probe exceeds budget or has no tiles")
    rows=[]
    for t in tiles:
        for bits in (4,5):
            for limbs in (1,2):
                r=dot_tile(t["a"],t["b"],bits,limbs,shots,seed+len(rows))
                rows.append({"operator":t["operator"],"row":t["row"],
                             "start":t["start"],**r})
    aggregate=[]
    for bits in (4,5):
        for limbs in (1,2):
            subset=[r for r in rows if r["bits"]==bits and r["limbs"]==limbs]
            energy=sum(r["native"]**2 for r in subset)
            sse=sum((r["measured"]-r["native"])**2 for r in subset)
            aggregate.append({"bits":bits,"limbs":limbs,"tiles":len(subset),
                "relative_rmse":math.sqrt(sse/energy) if energy else None,
                "max_encoded_readout_error":max(r["encoded_readout_error"] for r in subset),
                "circuits":sum(r["circuits"] for r in subset),
                "shots":sum(r["shots"] for r in subset)})
    if sum(r["circuits"] for r in rows)!=planned:
        raise RuntimeError("Integer probe resource mismatch")
    return {"status":"INTEGER_PROBE_COMPLETE","tiles":len(tiles),
            "circuits":planned,"shots":planned*shots,"aggregate":aggregate,"rows":rows,
            "full_model_integer_mac":False,
            "note":"Real deterministic model operand tiles, not full projected outputs or quality gates"}
