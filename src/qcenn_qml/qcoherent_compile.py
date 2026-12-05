"""Static reversible compiler for V4.1.
Per-scalar Boolean algebraic normal form (ANF), or exact minterms if cheaper.
Checkpoint segments compute, copy live-outs, and uncompute local workspace.
No measurement, reset, input-dependent circuit synthesis, or classical
activation reconstruction. Boundary registers remain until final reversal.
"""
from collections import Counter
from .qwen35_qcoherent import Program


def _terms(values,width):
    """Output masks for XOR of AND monomials (Boolean Möbius transform)."""
    coeff=list(values)
    for k in range(width):
        for m in range(1<<width):
            if m&(1<<k): coeff[m]^=coeff[m^(1<<k)]
    return [(m,y) for m,y in enumerate(coeff) if y]


def _prepare(graph):
    b=graph.f.bits; descriptions={}; counts={}
    for i,node in enumerate(graph.nodes[graph.ninputs:],graph.ninputs):
        if node.kind=="select":
            flag,a,c=node.args
            if (a in graph.raw_nodes)!=(c in graph.raw_nodes):
                raise ValueError("Mixed selector")
            if graph.scales[a]!=graph.scales[c] or graph.scales[a]!=graph.scales[i]:
                raise ValueError("Selector scale mismatch")
            descriptions[i]=("select",node.args,[])
            counts[i]=b if a==c else 3*b
            continue
        args,values=graph.local_table(i)
        width=b*len(args)
        anf=_terms(values,width)
        minterms=[(m,y) for m,y in enumerate(values) if y]
        def cost(terms,mode):
            return sum(2*max(0,(m.bit_count() if mode=="anf" else width)-1)
                       +y.bit_count()+(2*(width-m.bit_count()) if mode=="minterms" else 0)
                       for m,y in terms)
        a,m=cost(anf,"anf"),cost(minterms,"minterms")
        mode,terms,n=("anf",anf,a) if a<=m else ("minterms",minterms,m)
        descriptions[i]=(mode,args,terms); counts[i]=n
    return descriptions,counts


def _layout(graph,outputs,segment_nodes):
    n=len(graph.nodes); first=graph.ninputs; b=graph.f.bits
    if not isinstance(segment_nodes,int) or segment_nodes<0: raise ValueError("Segment length")
    if any(not 0<=i<n for i in outputs): raise ValueError("Output node")
    if not segment_nodes:
        segments=[(first,n,[])]
        permanent={i:i for i in range(n)}
        return segments,permanent,n,0
    size=segment_nodes
    last=[-1]*n
    for i,node in enumerate(graph.nodes):
        for a in node.args: last[a]=max(last[a],i)
    for i in outputs: last[i]=n
    segments=[]
    permanent={i:i for i in range(first)}
    for start in range(first,n,size):
        end=min(start+size,n)
        live=[i for i in range(start,end) if last[i]>=end]
        for i in live: permanent[i]=len(permanent)
        segments.append((start,end,live))
    return segments,permanent,len(permanent),min(size,n-first)


def plan_optimized(graph,outputs,*,segment_nodes=64,prepared=None):
    if graph.scales is None: raise RuntimeError("Calibrate first")
    desc,counts=_prepare(graph) if prepared is None else prepared
    segments,perm,persistent,temp=_layout(graph,outputs,segment_nodes)
    b=graph.f.bits; scratch=2*b-1
    copied=sum(len(live) for _,_,live in segments)
    # Unsegmented: compute -> output copy -> reverse.
    # Segmented: compute -> boundary copy -> reverse within segment,
    # then output copy and reversal of the complete schedule.
    ops=sum(counts.values())
    gates=(4*ops+2*b*copied if segment_nodes else 2*ops)+b*len(outputs)
    n=(persistent+temp)*b+scratch+b*len(outputs)
    return {"logical_qubits":n,"input_qubits":graph.ninputs*b,
            "output_qubits":b*len(outputs),"workspace_qubits":n-graph.ninputs*b-b*len(outputs),
            "logical_gates":gates,"graph_nodes":len(graph.nodes),"segment_nodes":segment_nodes,
            "segments":len(segments),"boundary_words":persistent-graph.ninputs if segment_nodes else 0,
            "local_workspace_words":temp,"scalar_gate_methods":dict(Counter(v[0] for v in desc.values())),
            "intermediate_measurements":0,"intermediate_resets":0,"state_reencodings":0,
            "circuit_model":"X/CX/CCX static Boolean scalar synthesis with reversible checkpoint segments"}


def compile_optimized(graph,outputs,*,segment_nodes=64,max_qubits=5000,max_gates=10000000):
    prepared=_prepare(graph)
    plan=plan_optimized(graph,outputs,segment_nodes=segment_nodes,prepared=prepared)
    if plan["logical_qubits"]>max_qubits or plan["logical_gates"]>max_gates:
        raise RuntimeError("Resource budget exceeded before allocating gates")
    desc,_=prepared
    segments,permanent,persistent,temp=_layout(graph,outputs,segment_nodes)
    b=graph.f.bits; end=(persistent+temp)*b
    scratch=list(range(end,end+2*b-1)); gates=[]
    def wires(word): return list(range(word*b,(word+1)*b))
    def emit(op,*w):
        if len(set(w))!=len(w): raise RuntimeError("Aliased gate wires")
        gates.append((op,*w))
    def copy(a,c):
        for x,y in zip(a,c,strict=True): emit("cx",x,y)
    def compute(i,loc):
        mode,args,terms=desc[i]; out=wires(loc(i))
        if mode=="select":
            f,a,c=args; flag=wires(loc(f))[0]
            for x,y,z in zip(wires(loc(a)),wires(loc(c)),out,strict=True):
                emit("cx",x,z)
                if x!=y: emit("ccx",flag,x,z); emit("ccx",flag,y,z)
            return
        all_controls=[w for a in args for w in wires(loc(a))]
        for mask,val in terms:
            flips=[] if mode=="anf" else [w for k,w in enumerate(all_controls) if not(mask>>k&1)]
            controls=[w for k,w in enumerate(all_controls) if mask>>k&1] if mode=="anf" else all_controls
            for w in flips: emit("x",w)
            ladder=[]
            if len(controls)>=2:
                ladder.append((controls[0],controls[1],scratch[0]))
                for k in range(2,len(controls)):
                    ladder.append((scratch[k-2],controls[k],scratch[k-1]))
                for w in ladder: emit("ccx",*w)
            for k,z in enumerate(out):
                if val>>k&1:
                    if not controls: emit("x",z)
                    else: emit("cx",scratch[len(controls)-2] if ladder else controls[0],z)
            for w in reversed(ladder): emit("ccx",*w)
            for w in reversed(flips): emit("x",w)
    for start,stop,live in segments:
        def loc(i):
            return persistent+i-start if segment_nodes and start<=i<stop else permanent[i]
        offset=len(gates)
        for i in range(start,stop): compute(i,loc)
        if segment_nodes:
            compute_ops=gates[offset:]
            for i in live: copy(wires(loc(i)),wires(permanent[i]))
            gates.extend(reversed(compute_ops))
    forward=len(gates)
    output_wires=list(range(end+len(scratch),plan["logical_qubits"]))
    src=[w for i in outputs for w in wires(permanent[i])]
    copy(src,output_wires)
    gates.extend(reversed(gates[:forward]))
    if len(gates)!=plan["logical_gates"]: raise RuntimeError("Preflight gate-count mismatch")
    return Program(plan["logical_qubits"],graph.ninputs*b,output_wires,
                   list(range(graph.ninputs*b,end+len(scratch))),gates,dict(Counter(x[0] for x in gates)))
