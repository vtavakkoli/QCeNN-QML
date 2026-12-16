"""Frozen inference. No teacher, optimization, test labels or analytic predictor."""

from pathlib import Path
import argparse, json, os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--width", type=int, choices=(6, 7, 8), default=8)
    parser.add_argument("--arm", choices=("soft", "hard", "laya"), default="soft")
    parser.add_argument("--root", type=Path, default=Path("verified"))
    parser.add_argument("--seed", type=int, default=411)
    parser.add_argument(
        "--qasm", type=Path, help="Optional file for the bound OpenQASM 2 circuit"
    )
    args = parser.parse_args()
    os.environ["LAYA_QUBITS"] = str(args.width)
    from model import features, encode, S
    from circuit import suffix, model_circuit, decode, mode
    from qiskit_aer import AerSimulator
    import numpy as np

    req = json.loads(args.request.read_text())
    path = args.root / f"w{args.width}" / "models" / (args.arm + ".json")
    if not path.is_file():
        parser.error("That model is unavailable. Widths 6 and 7 use --arm soft.")
    models = json.loads(path.read_text())
    choices = [
        m
        for m in models
        if (m["workflow"], m["question"]) == (req["workflow"], req["question"])
    ]
    if len(choices) != 1:
        parser.error("Unknown workflow or question. See schemas.json.")
    m = choices[0]
    if m["width"] != args.width or m["arm"] != args.arm:
        raise ValueError("Wrong checkpoint")
    data = features(req["state"], m["workflow"])
    a = encode(data[None], m["mix"], m["scale"])[0]
    if not np.isclose(a @ a, 1.0):
        raise ValueError("Degenerate input")
    c = model_circuit(a, suffix(np.asarray(m["reflections"])))
    if args.qasm:
        from qiskit import qasm2

        with args.qasm.open("x") as out:
            out.write(qasm2.dumps(c))
    sim = AerSimulator(
        method="statevector", max_parallel_threads=1, fusion_enable=False
    )
    res = sim.run(c, seed_simulator=args.seed, shots=S).result()
    h = decode(res.get_counts(), len(m["labels"]))
    winner = mode(h)
    print(
        json.dumps(
            dict(
                prediction=m["labels"][winner] if winner >= 0 else None,
                counts=dict(zip(m["labels"], h.tolist())),
                shots=S,
                depth=c.depth(),
                ops=dict(c.count_ops()),
                width=c.num_qubits,
                simulator="Aer CPU",
                arm=args.arm,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
