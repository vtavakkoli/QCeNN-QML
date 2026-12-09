"""V6.3.1 exact bit-level reversible compiler for a frozen ScaledGraph.

All scheduling and Boolean specialization are input-independent. A bit is
released only by executing its inverse computation with intact or coherently
recomputed controls. No reset, measurement, host activation or table of
whole-model outputs is used. Constant folding is restricted to local scalar
functions and static coefficients.
"""
from collections import Counter
from dataclasses import dataclass
import heapq
from .qcoherent_compile import _terms
from .qwen35_qcoherent import Program

ZERO, ONE = -1, -2
CONSTANTS = {ZERO: 0, ONE: 1}


def const(v):
    return ONE if v else ZERO


@dataclass
class BitGraph:
    ninputs: int
    # Bit IDs below ninputs are immutable inputs. Other IDs are computed
    # by XOR of AND monomials of earlier IDs.
    polynomials: dict
    outputs: tuple
    stats: dict


def _toggle(terms, term):
    if term in terms:
        terms.remove(term)
    else:
        terms.add(term)


def _product(*refs):
    if ZERO in refs:
        return None
    return tuple(sorted(set(x for x in refs if x != ONE)))


def specialize(graph, outputs):
    """Compile each local scalar truth table after substituting static bits.

    Constants and pure bit aliases require no registers; dependencies and
    output ordering remain exact for EVERY packed input, not just examples.
    """
    if graph.scales is None:
        raise RuntimeError("Frozen scales required")
    b = graph.f.bits
    ninputs = graph.ninputs * b
    refs = [tuple(range(i*b, (i+1)*b)) for i in range(graph.ninputs)]
    polys = {}
    stats = Counter()
    def intern(terms):
        terms = tuple(sorted(terms, key=lambda x: (len(x), x)))
        if not terms:
            stats["constant_bits"] += 1
            return ZERO
        if terms == ((),):
            stats["constant_bits"] += 1
            return ONE
        if len(terms) == 1 and len(terms[0]) == 1:
            stats["aliased_bits"] += 1
            return terms[0][0]
        i = ninputs + len(polys)
        polys[i] = terms
        return i

    for i, node in enumerate(graph.nodes[graph.ninputs:], graph.ninputs):
        if node.kind == "select":
            f, a, c = node.args
            if (a in graph.raw_nodes) != (c in graph.raw_nodes):
                raise ValueError("Mixed selector")
            if graph.scales[a] != graph.scales[c] or graph.scales[a] != graph.scales[i]:
                raise ValueError("Selector scale mismatch")
            flag = refs[f][0]
            row = []
            for x, y in zip(refs[a], refs[c], strict=True):
                terms = set()
                for term in (_product(x), _product(flag, x), _product(flag, y)):
                    if term is not None:
                        _toggle(terms, term)
                row.append(intern(terms))
            refs.append(tuple(row))
            continue
        args, table = graph.local_table(i)
        flat = tuple(r for arg in args for r in refs[arg])
        dynamic = tuple(sorted(set(r for r in flat if r >= 0)))
        positions = {r: j for j, r in enumerate(dynamic)}
        values = []
        for packed in range(1 << len(dynamic)):
            address = 0
            for j, r in enumerate(flat):
                bit = CONSTANTS[r] if r < 0 else (packed >> positions[r]) & 1
                address |= bit << j
            values.append(table[address])
        terms_by_bit = [set() for _ in range(b)]
        for mask, value in _terms(values, len(dynamic)):
            term = tuple(r for j, r in enumerate(dynamic) if mask >> j & 1)
            for k in range(b):
                if value >> k & 1:
                    _toggle(terms_by_bit[k], term)
        refs.append(tuple(intern(terms) for terms in terms_by_bit))

    result = tuple(r for i in outputs for r in refs[i])
    # Exact output-cone pruning, based only on the symbolic DAG.
    needed = set()
    todo = [r for r in result if r in polys]
    while todo:
        r = todo.pop()
        if r in needed:
            continue
        needed.add(r)
        todo.extend(a for term in polys[r] for a in term if a in polys)
    kept = {r: terms for r, terms in polys.items() if r in needed}
    stats.update({"scalar_nodes": len(graph.nodes),
                  "computed_bits_before_pruning": len(polys),
                  "pruned_bits": len(polys)-len(kept),
                  "computed_bits": len(kept)})
    return BitGraph(ninputs, kept, result, dict(stats))


def _term_cost(k):
    return 1 if k <= 2 else 2*k-3


class GateBudgetExceeded(RuntimeError):
    pass


def schedule(bits, cleanup_budget=8, max_gates=20_000_000):
    """Static reversible pebbling: forward topological pass, eager inverse
    last-use cleanup; bounded ancestor recomputation if controls were freed.
    End by copying outputs and reversing the exact forward schedule.

    cleanup_budget is the maximum missing ancestor bits rebuilt per erase;
    zero still performs all possible direct uncomputations. The scheduler
    deliberately does not claim optimal pebbling or a universal width bound.
    """
    if cleanup_budget < 0 or max_gates < 1:
        raise ValueError("Invalid resource limits")
    deps = {r: tuple(sorted({a for term in p for a in term}))
            for r, p in bits.polynomials.items()}
    cost = {r: sum(_term_cost(len(t)) for t in p)
            for r, p in bits.polynomials.items()}
    order = sorted(deps)
    last = {r: -1 for r in order}
    for r in order:
        for a in deps[r]:
            if a in last:
                last[a] = max(last[a], r)
    stop = max(order, default=bits.ninputs)+1
    for r in bits.outputs:
        if r in last:
            last[r] = stop
    scratch = max((max(0,len(t)-2) for p in bits.polynomials.values() for t in p), default=0)
    resident = {r:r for r in range(bits.ninputs)}
    free = []
    slots = bits.ninputs
    operations = []
    gate_sum = 0
    direct = recomputed = rebuilt = 0
    peak = slots
    copy_count = sum(r != ZERO for r in bits.outputs)
    if copy_count > max_gates:
        raise GateBudgetExceeded("Output-copy gate budget exceeded")

    def toggle(r, slot):
        nonlocal gate_sum
        locations = tuple((a, resident[a]) for a in deps[r])
        if slot in (s for _,s in locations):
            raise RuntimeError("Aliased target and controls")
        gate_sum += cost[r]
        if 2*gate_sum+copy_count > max_gates:
            raise GateBudgetExceeded("Logical gate budget exceeded during scheduling")
        operations.append((r,slot,locations))

    def put(r):
        nonlocal slots, peak
        if r in resident or any(a not in resident for a in deps[r]):
            raise RuntimeError("Invalid reversible compute")
        if free:
            slot = heapq.heappop(free)
        else:
            slot = slots
            slots += 1
        toggle(r,slot)
        resident[r] = slot
        peak = max(peak,len(resident))

    def erase(r):
        slot = resident[r]
        toggle(r,slot)
        del resident[r]
        heapq.heappush(free,slot)

    def missing_controls(r):
        missing = set()
        todo = list(deps[r])
        while todo:
            a = todo.pop()
            if a in resident or a in missing:
                continue
            if a not in deps:
                raise RuntimeError("Immutable input lost")
            missing.add(a)
            if len(missing) > cleanup_budget:
                return None
            todo.extend(deps[a])
        return sorted(missing)

    dead = set()
    expires = {}
    for r,end in last.items():
        expires.setdefault(end,[]).append(r)
    for r in order:
        put(r)
        dead.update(expires.get(r,()))
        if last[r] < r:
            dead.add(r)
        # Repeatedly clear candidates, preferring direct uncomputation.
        # Missing controls can only be older nodes in the DAG.
        while dead:
            eligible = []
            for old in sorted(dead):
                missing = missing_controls(old)
                if missing is not None:
                    # Prefer cheapest/lowest-space recomputation, then
                    # deterministic oldest ID.
                    eligible.append((len(missing), sum(cost[x] for x in missing), old, missing))
            if not eligible:
                break
            _,_,old,missing = min(eligible)
            for a in missing:
                put(a)
            erase(old)
            for a in reversed(missing):
                erase(a)
            dead.remove(old)
            if missing:
                recomputed += 1
                rebuilt += len(missing)
            else:
                direct += 1

    # No dynamic output is ever cleared before this copy.
    output_sources = tuple(r if r < 0 else resident[r] for r in bits.outputs)
    out_start = slots+scratch
    width = out_start+len(bits.outputs)
    plan = {"logical_qubits":width, "input_qubits":bits.ninputs,
            "output_qubits":len(bits.outputs),
            "workspace_qubits":width-bits.ninputs-len(bits.outputs),
            "logical_gates":2*gate_sum+copy_count,
            "forward_bit_toggles":len(operations),
            "peak_resident_bits":peak, "allocated_bit_slots":slots,
            "scratch_qubits":scratch, "direct_uncomputations":direct,
            "recomputation_uncomputations":recomputed, "recomputed_bits":rebuilt,
            "resident_at_output":len(resident), "cleanup_budget":cleanup_budget,
            "intermediate_measurements":0, "intermediate_resets":0,
            "state_reencodings":0, "circuit_model":"X/CX/CCX static bit ANF and reversible pebbling",
            **bits.stats}
    return plan,operations,output_sources


def choose_schedule(bits, cleanup_budgets=(0,2,8,32,128), max_gates=20_000_000):
    """Return the narrowest candidate under gate budget, plus all trial plans."""
    trials=[]; best=None
    for budget in dict.fromkeys(cleanup_budgets):
        try:
            candidate=schedule(bits,budget,max_gates)
        except GateBudgetExceeded as e:
            trials.append({"cleanup_budget":budget,"status":"BLOCKED_GATE_BUDGET","error":str(e)})
            continue
        p=candidate[0]
        trials.append({"status":"PLANNED",**p})
        key=(p["logical_qubits"],p["logical_gates"],budget)
        if best is None or key<best[0]:
            best=(key,candidate)
    return (None if best is None else best[1]),trials


def compile_schedule(bits, scheduled, *, max_qubits=32, max_gates=20_000_000):
    plan, operations, output_sources = scheduled
    if plan["logical_qubits"] > max_qubits or plan["logical_gates"] > max_gates:
        raise RuntimeError("Resource budget exceeded before gate allocation")
    gates=[]
    scratch = list(range(plan["allocated_bit_slots"],
                         plan["allocated_bit_slots"]+plan["scratch_qubits"]))
    def emit(op,*w):
        if len(set(w))!=len(w):
            raise RuntimeError("Aliased reversible gate")
        gates.append((op,*w))
    for r,slot,locations in operations:
        loc=dict(locations)
        for term in bits.polynomials[r]:
            controls=[loc[a] for a in term]
            k=len(controls)
            if k==0:
                emit("x",slot)
            elif k==1:
                emit("cx",controls[0],slot)
            elif k==2:
                emit("ccx",*controls,slot)
            else:
                ladder=[(controls[0],controls[1],scratch[0])]
                for j in range(2,k-1):
                    ladder.append((scratch[j-2],controls[j],scratch[j-1]))
                for w in ladder:
                    emit("ccx",*w)
                emit("ccx",scratch[k-3],controls[-1],slot)
                for w in reversed(ladder):
                    emit("ccx",*w)
    forward=len(gates)
    start=plan["logical_qubits"]-len(output_sources)
    output_wires=list(range(start,plan["logical_qubits"]))
    for r,w in zip(output_sources,output_wires,strict=True):
        if r==ONE:
            emit("x",w)
        elif r!=ZERO:
            emit("cx",r,w)
    gates.extend(reversed(gates[:forward]))
    if len(gates)!=plan["logical_gates"]:
        raise RuntimeError("Exact planned/emitted gate-count mismatch")
    return Program(plan["logical_qubits"],bits.ninputs,output_wires,
                   list(range(bits.ninputs,start)),gates,dict(Counter(x[0] for x in gates)))
