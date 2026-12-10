## QCeNN-Laya 1.0.0 — experimental evidence

The following runs use distinct model families and cohorts; their metrics must not be pooled.

| Run | Metric | Result |
|---|---|---|
| Typed pilot (24 wires, 32 cases, 160 decisions) | Teacher agreement | 103/160 (64.4%), case-bootstrap 95% CI 56.3–71.9%; TV 0.186; prior agreement 47.5% |
| Disjoint typed confirmation (24 wires, 32 cases, 160 decisions) | Teacher agreement | 104/160 (65.0%), case-bootstrap 95% CI 56.9–72.5%; TV 0.187; prior agreement 48.1% |
| FastEval CPU reference (24 wires, 300 decisions) | Gold accuracy | Teacher 84/300 (28.0%); quantum 70/300 (23.3%); classical 66/300 (22.0%) |
| LRZ fixed-gate core: Typed Decisions | Gold accuracy | 101/250 (40.4%) |
| LRZ fixed-gate core: AG News | Gold accuracy | 19/50 (38%) |
| LRZ fixed-gate core: Emotion | Gold accuracy | 7/50 (14%) |
| LRZ fixed-gate core: Banking77 | Gold accuracy | 2/50 (4%) |

The typed pilots missed their quality gates. FastEval used 513 fitted coefficients, 384 ARC train and 64 validation questions, 1,024 shots/item (307,200 total), and 13 vs 9 discordant correct predictions (exact McNemar p=0.523). The LRZ four-task numbers are preliminary operator-reported terminal summaries (50 cases/task, 400 decisions, configured 1,024 shots/decision). Paired teacher/classical results, resource counts, checkpoint hashes and complete reports are not yet archived here. No hardware execution or quantum advantage is claimed.

### Layerwise circuit construction

The fixed-gate core is a newly constructed student, not a layer-by-layer transfer of the teacher's Transformer weights. It builds (1) fixed lexical feature folding, (2) learned single-wire RY offsets, (3) disjoint CX parity cells, (4) prefix-conditioned RY decision levels, (5) legal-label masking through controlled rotations, and (6) terminal answer-register measurement. At level l, the conditional right-branch probability is (1 - v_l cos(theta))/2 for an admissible branch, with v_l the product of the cosines of the memory angles. Illegal right branches have probability zero. The bound-angle FastEval variant additionally evaluates a learned classical angle map. The structural combination is the architectural contribution; its constituent gates and uniformly controlled rotation synthesis are established primitives. The ideal output law admits efficient classical evaluation.

Source: [typed pilots](https://github.com/vtavakkoli/QCeNN-QML/blob/main/docs/QCeNN_LAYA_V060.md), [FastEval reference](https://github.com/vtavakkoli/QCeNN-QML/blob/main/docs/LAYA_FAST50_LRZ.md), [fixed-gate implementation](https://github.com/vtavakkoli/QCeNN-QML/blob/main/docs/LAYA_QUANTUM_CORE.md); latest four-task scores from LRZ operator terminal summary.
