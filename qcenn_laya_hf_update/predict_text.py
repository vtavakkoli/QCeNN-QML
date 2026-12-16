#!/usr/bin/env python3
"""Standalone QCeNN-Laya text inference using Qiskit Aer CPU simulation."""

from __future__ import annotations

import argparse
import json
import re
import zlib
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator
from scipy.linalg import hadamard
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

AG_LABELS = ["World", "Sports", "Business", "Sci/Tech"]

BANK_LABELS = [
    "activate_my_card",
    "age_limit",
    "apple_pay_or_google_pay",
    "atm_support",
    "automatic_top_up",
    "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit",
    "beneficiary_not_allowed",
    "cancel_transfer",
    "card_about_to_expire",
    "card_acceptance",
    "card_arrival",
    "card_delivery_estimate",
    "card_linking",
    "card_not_working",
    "card_payment_fee_charged",
    "card_payment_not_recognised",
    "card_payment_wrong_exchange_rate",
    "card_swallowed",
    "cash_withdrawal_charge",
    "cash_withdrawal_not_recognised",
    "change_pin",
    "compromised_card",
    "contactless_not_working",
    "country_support",
    "declined_card_payment",
    "declined_cash_withdrawal",
    "declined_transfer",
    "direct_debit_payment_not_recognised",
    "disposable_card_limits",
    "edit_personal_details",
    "exchange_charge",
    "exchange_rate",
    "exchange_via_app",
    "extra_charge_on_statement",
    "failed_transfer",
    "fiat_currency_support",
    "get_disposable_virtual_card",
    "get_physical_card",
    "getting_spare_card",
    "getting_virtual_card",
    "lost_or_stolen_card",
    "lost_or_stolen_phone",
    "order_physical_card",
    "passcode_forgotten",
    "pending_card_payment",
    "pending_cash_withdrawal",
    "pending_top_up",
    "pending_transfer",
    "pin_blocked",
    "receiving_money",
    "Refund_not_showing_up",
    "request_refund",
    "reverted_card_payment?",
    "supported_cards_and_currencies",
    "terminate_account",
    "top_up_by_bank_transfer_charge",
    "top_up_by_card_charge",
    "top_up_by_cash_or_cheque",
    "top_up_failed",
    "top_up_limits",
    "top_up_reverted",
    "topping_up_by_card",
    "transaction_charged_twice",
    "transfer_fee_charged",
    "transfer_into_account",
    "transfer_not_received_by_recipient",
    "transfer_timing",
    "unable_to_verify_identity",
    "verify_my_identity",
    "verify_source_of_funds",
    "verify_top_up",
    "virtual_card_not_working",
    "visa_or_mastercard",
    "why_verify_identity",
    "wrong_amount_of_cash_received",
    "wrong_exchange_rate_for_cash_withdrawal"
]



def gray(index: int) -> int:
    return index ^ (index >> 1)


def build_tables(width: int):
    tables = {}
    for level in range(width):
        size = 1 << level
        matrix = hadamard(size)[[gray(i) for i in range(size)]] / size
        flips = [
            (gray(i) ^ gray((i + 1) % size)).bit_length() - 1
            for i in range(size)
        ]
        tables[level] = matrix, flips
    return tables


def hash_vector(text: str, dimension: int) -> np.ndarray:
    words = re.findall(r"\w+", text.casefold())
    vector = np.zeros(dimension, dtype=np.float64)
    vector[0] = 1.0
    for word in words:
        tokens = ["w:" + word] + [
            "c:" + word[index : index + 3]
            for index in range(len(word) - 2)
        ]
        for token in tokens:
            hashed = zlib.crc32(token.encode("utf-8"))
            weight = 1.0 if token.startswith("w:") else 0.35
            vector[1 + hashed % (dimension - 1)] += (
                (1.0 if hashed >> 31 else -1.0) * weight
            )
    return vector / np.linalg.norm(vector)


def transform(features, singular, power, mean, scale):
    normalized = normalize((features - mean) / (singular ** power))
    return np.column_stack(
        [np.full(len(normalized), np.sqrt(1.0 - scale**2)), scale * normalized]
    )


def load_checkpoint(path: Path, width: int):
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        model = {key: archive[key] for key in archive.files}
    if "qubits" in model and int(model["qubits"]) != width:
        raise ValueError(f"{path.name} was trained for {int(model['qubits'])} qubits.")
    if "amplitude_dimension" in model and int(model["amplitude_dimension"]) != 2**width:
        raise ValueError(f"{path.name} has an incompatible amplitude dimension.")
    if model["reflections"].shape[1] != 2**width:
        raise ValueError(f"{path.name} reflection width does not match --qubits.")
    return model


def ag_features(texts, model_dir: Path, model, width: int):
    encoder_path = model_dir / "ag-encoder.npz"
    if not encoder_path.is_file():
        raise FileNotFoundError(f"AG News encoder not found: {encoder_path}")
    with np.load(encoder_path, allow_pickle=False) as archive:
        if "qubits" in archive and int(archive["qubits"]) != width:
            raise ValueError("AG News encoder width does not match the checkpoint.")
        if "amplitude_dimension" in archive and int(archive["amplitude_dimension"]) != 2**width:
            raise ValueError("AG News encoder amplitude dimension is incompatible.")
        vectorizer = TfidfVectorizer(
            sublinear_tf=True,
            ngram_range=(1, 2),
            vocabulary=archive["terms"].astype(str).tolist(),
            stop_words="english",
        )
        vectorizer.idf_ = archive["idf"]
        projected = vectorizer.transform(texts) @ archive["projection"].T
    return transform(
        np.asarray(projected),
        model["singular"],
        float(model["power"]),
        model["mean"],
        float(model["scale"]),
    )


def bank_features(texts, model, width: int):
    dimension = 2**width
    hashed = np.stack([hash_vector(text, dimension)[1:] for text in texts])
    return transform(
        hashed,
        np.ones(dimension - 1, dtype=np.float64),
        0.0,
        model["mean"],
        float(model["scale"]),
    )


def loader(state: np.ndarray, width: int, dimension: int, tables):
    if state.shape != (dimension,) or not np.isclose(state @ state, 1.0):
        raise ValueError("Input state must be a normalized amplitude vector.")
    circuit = QuantumCircuit(width)
    for level in range(width):
        size = 1 << level
        values = state.reshape(size, 2, -1)
        if level < width - 1:
            values = np.linalg.norm(values, axis=-1)
        else:
            values = values[..., 0]
        angles = 2.0 * np.arctan2(values[:, 1], values[:, 0])
        matrix, flips = tables[level]
        target = width - 1 - level
        for angle, flip in zip(matrix @ angles, flips):
            circuit.ry(float(angle), target)
            if size > 1:
                circuit.cx(target + 1 + flip, target)
    return circuit


def phase_zero(width: int, dimension: int):
    circuit = QuantumCircuit(width)
    for target in range(width):
        size = 1 << target
        for index in range(size):
            circuit.rz(-2.0 * np.pi / dimension, target)
            if target:
                control = (
                    gray(index) ^ gray((index + 1) % size)
                ).bit_length() - 1
                circuit.cx(control, target)
    return circuit


def fixed_suffix(reflections, width: int, dimension: int, tables):
    circuit = QuantumCircuit(width)
    zero_phase = phase_zero(width, dimension)
    for reflection in reflections:
        preparation = loader(reflection, width, dimension, tables)
        circuit.compose(preparation.inverse(), inplace=True, copy=False)
        circuit.compose(zero_phase, inplace=True, copy=False)
        circuit.compose(preparation, inplace=True, copy=False)
    return circuit


def sample_batch(states, reflections, width: int, shots: int, seed: int):
    dimension = 1 << width
    tables = build_tables(width)
    class_count = len(reflections)
    parameters = ParameterVector("a", dimension - 1)
    circuit = QuantumCircuit(width, width)
    parameter_values = []
    parameter_index = 0

    for level in range(width):
        size = 1 << level
        values = states.reshape(len(states), size, 2, -1)
        if level < width - 1:
            values = np.linalg.norm(values, axis=-1)
        else:
            values = values[..., 0]
        angles = 2.0 * np.arctan2(values[:, :, 1], values[:, :, 0])
        matrix, flips = tables[level]
        parameter_values.extend((matrix @ angles.T).tolist())
        target = width - 1 - level
        for flip in flips:
            circuit.ry(parameters[parameter_index], target)
            parameter_index += 1
            if level:
                circuit.cx(target + 1 + flip, target)

    circuit.compose(
        fixed_suffix(reflections, width, dimension, tables),
        inplace=True,
        copy=False,
    )
    if parameter_index != len(parameters) or len(parameter_values) != len(parameters):
        raise RuntimeError("Amplitude-loader parameter count mismatch.")

    resources = {
        "depth": circuit.depth() + 1,
        "operations": {**dict(circuit.count_ops()), "measure": width},
    }
    circuit.save_probabilities()
    circuit.measure(range(width), range(width))
    simulator = AerSimulator(
        method="statevector",
        max_parallel_threads=1,
        fusion_enable=False,
        runtime_parameter_bind_enable=True,
    )
    result = simulator.run(
        circuit,
        parameter_binds=[dict(zip(parameters, parameter_values))],
        seed_simulator=seed,
        shots=shots,
    ).result()
    if not result.success or len(result.results) != len(states):
        raise RuntimeError("Qiskit Aer did not return one result per input.")

    records = []
    for index, state in enumerate(states):
        class_counts = np.zeros(class_count, dtype=np.int64)
        for bitstring, count in result.get_counts(index).items():
            class_counts[int(bitstring, 2) % class_count] += count
        probabilities = np.asarray(result.data(index)["probabilities"])
        transformed = state.copy()
        for reflection in reflections:
            transformed -= 2.0 * (transformed @ reflection) * reflection
        expected = transformed**2
        total_variation = float(np.abs(probabilities - expected).sum() / 2.0)
        if total_variation >= 1e-10:
            raise RuntimeError("Circuit probabilities failed the analytic consistency check.")
        class_probabilities = np.bincount(
            np.arange(dimension) % class_count,
            weights=probabilities,
            minlength=class_count,
        )
        maximum = class_counts.max()
        predicted = (
            int(np.argmax(class_counts))
            if np.count_nonzero(class_counts == maximum) == 1
            else -1
        )
        records.append(
            {
                "counts": class_counts.tolist(),
                "predicted_class_id": None if predicted < 0 else predicted,
                "ideal_probabilities": class_probabilities.tolist(),
                "sampled_confidence": (
                    None if predicted < 0 else float(class_counts[predicted] / shots)
                ),
                "tie": predicted < 0,
            }
        )
    return resources, records


def load_label_names(path: Path | None):
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [str(value) for value in data]
    if isinstance(data, dict):
        return {int(key): str(value) for key, value in data.items()}
    raise ValueError("--labels-json must contain a JSON list or object.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("ag", "bank"), required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--qubits", type=int, choices=(7, 8), default=8)
    parser.add_argument("--text", action="append", default=[], help="Input text; repeat this option for multiple examples.")
    parser.add_argument("--text-file", type=Path, help="UTF-8 text file with one example per line.")
    parser.add_argument("--labels-json", type=Path, help="Optional JSON list/object mapping Banking77 class IDs to names.")
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    texts = list(args.text)
    if args.text_file:
        texts.extend(
            line.strip()
            for line in args.text_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    if not texts:
        parser.error("Provide at least one --text or --text-file input.")
    if args.shots < 1:
        parser.error("--shots must be a positive integer.")

    model_dir = args.model_dir.expanduser().resolve()
    if args.task == "ag":
        model = load_checkpoint(model_dir / "ag.npz", args.qubits)
        if len(model["reflections"]) != 4:
            raise ValueError("AG News checkpoint must contain four class reflections.")
        states = ag_features(texts, model_dir, model, args.qubits)
        labels = AG_LABELS
    else:
        model = load_checkpoint(model_dir / "bank-hash.npz", args.qubits)
        if len(model["reflections"]) != 77:
            raise ValueError("Banking77 checkpoint must contain 77 class reflections.")
        states = bank_features(texts, model, args.qubits)
        labels = load_label_names(args.labels_json) or BANK_LABELS

    if not np.allclose(np.sum(states**2, axis=1), 1.0, atol=1e-10):
        raise ValueError("Feature encoder returned a non-normalized input state.")

    resources, predictions = sample_batch(
        states,
        model["reflections"],
        args.qubits,
        args.shots,
        args.seed,
    )
    for text, prediction in zip(texts, predictions, strict=True):
        class_id = prediction["predicted_class_id"]
        if class_id is None:
            label = None
        elif isinstance(labels, list):
            label = labels[class_id] if class_id < len(labels) else None
        elif isinstance(labels, dict):
            label = labels.get(class_id)
        else:
            label = None
        prediction["label"] = label
        prediction["text"] = text

    print(
        json.dumps(
            {
                "model": "vtava/QCeNN-Laya",
                "task": args.task,
                "qubits": args.qubits,
                "shots_per_input": args.shots,
                "backend": "Qiskit Aer statevector CPU simulator",
                "circuit_resources": resources,
                "predictions": predictions,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
