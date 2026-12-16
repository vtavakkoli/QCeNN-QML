"""High-level inference API for the released QCeNN-Laya checkpoints.

Text mode supports the fixed AG News and Banking77 classifiers.
Structured mode supports only the released Typed Decisions workflow/question
schemas. It does not interpret arbitrary prompts, instructions or criteria.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


DEFAULT_REPO = "vtava/QCeNN-Laya"
TEXT_BACKEND = "Qiskit Aer statevector CPU simulator"
TYPED_BACKEND = "Qiskit Aer CPU simulator"


class Router:
    """Load and run the public QCeNN-Laya text and structured-decision models.

    Parameters
    ----------
    qubits:
        Circuit width. Text checkpoints currently support 7 or 8 qubits;
        Typed Decisions supports 6, 7 or 8.
    shots:
        Terminal samples per text prediction. Typed Decisions uses its
        released fixed 4,096-shot protocol.
    seed:
        Base simulator seed.
    repo_id, revision:
        Hugging Face model repository and revision.
    cache_dir:
        Optional Hugging Face cache directory.
    model_dir:
        Optional local text-run directory containing ag.npz,
        ag-encoder.npz and bank-hash.npz. If omitted, the current run
        pointer is resolved from the Hugging Face repository.
    typed_model_dir:
        Optional local laya-v090 directory containing predict.py, model.py,
        circuit.py, schemas.json and verified/w{qubits}/models/soft.json.
        If omitted, Typed Decisions files are downloaded from the Hub.
    preload:
        Download both text checkpoints and the Typed Decisions checkpoint
        bundle during construction instead of lazily on first prediction.
    """

    def __init__(
        self,
        *,
        qubits: int = 8,
        shots: int = 4096,
        seed: int = 2026,
        repo_id: str = DEFAULT_REPO,
        revision: str = "main",
        cache_dir: str | Path | None = None,
        model_dir: str | Path | None = None,
        typed_model_dir: str | Path | None = None,
        preload: bool = False,
    ) -> None:
        if qubits not in (6, 7, 8):
            raise ValueError("qubits must be 6, 7 or 8.")
        if shots < 1:
            raise ValueError("shots must be a positive integer.")
        if not repo_id or not isinstance(repo_id, str):
            raise ValueError("repo_id must be a non-empty Hugging Face model ID.")

        self.qubits = int(qubits)
        self.shots = int(shots)
        self.seed = int(seed)
        self.repo_id = repo_id
        self.revision = revision
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        self.model_dir = Path(model_dir).expanduser().resolve() if model_dir else None
        self.typed_model_dir = (
            Path(typed_model_dir).expanduser().resolve()
            if typed_model_dir
            else None
        )
        self._text_run_dir: Path | None = None
        self._typed_root: Path | None = None
        self._schemas: dict[str, Any] | None = None
        self._text_module: Any | None = None

        if preload:
            if self.qubits in (7, 8):
                self._ensure_text_run("ag")
                self._ensure_text_run("bank")
            self._ensure_typed_bundle()

    def _hub_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "repo_id": self.repo_id,
            "repo_type": "model",
            "revision": self.revision,
        }
        if self.cache_dir is not None:
            kwargs["cache_dir"] = str(self.cache_dir)
        return kwargs

    def _snapshot(self, patterns: list[str]) -> Path:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "Install the Hugging Face client with "
                "'python -m pip install huggingface_hub'."
            ) from exc
        return Path(
            snapshot_download(
                **self._hub_kwargs(),
                allow_patterns=patterns,
            )
        )

    def _ensure_text_run(self, task: str) -> Path:
        if self.qubits not in (7, 8):
            raise ValueError("AG News and Banking77 text checkpoints support 7 or 8 qubits.")
        if self.model_dir is not None:
            directory = self.model_dir
        else:
            if self._text_run_dir is None:
                pointer_name = f"text-experiments/{self.qubits}q/current.json"
                try:
                    snapshot = self._snapshot([pointer_name])
                except Exception as exc:
                    raise RuntimeError(
                        f"Could not download {pointer_name} from {self.repo_id}. "
                        "Publish a text run with qcenn_laya_hf_update/upload_hf.py "
                        "so the repository has a current.json pointer."
                    ) from exc
                pointer_path = snapshot / pointer_name
                if not pointer_path.is_file():
                    raise FileNotFoundError(
                        f"The model repository is missing {pointer_name}. "
                        "Upload a text experiment before using text inference."
                    )
                pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
                if int(pointer.get("qubits", -1)) != self.qubits:
                    raise ValueError(
                        f"The current text run is {pointer.get('qubits')} qubits, "
                        f"but this Router was configured for {self.qubits}."
                    )
                run_dir = str(pointer.get("run_dir", "")).strip("/")
                expected_prefix = f"text-experiments/{self.qubits}q/"
                if (
                    not run_dir.startswith(expected_prefix)
                    or ".." in Path(run_dir).parts
                ):
                    raise ValueError("The Hub current.json contains an unsafe run_dir.")
                self._text_run_dir = Path(run_dir)
            run_dir = self._text_run_dir.as_posix()
            required = (
                ["ag.npz", "ag-encoder.npz"]
                if task == "ag"
                else ["bank-hash.npz"]
            )
            patterns = [f"{run_dir}/{name}" for name in required]
            snapshot = self._snapshot(patterns)
            directory = snapshot / run_dir

        required = (
            ["ag.npz", "ag-encoder.npz"]
            if task == "ag"
            else ["bank-hash.npz"]
        )
        missing = [name for name in required if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing {task} model files in {directory}: {missing}. "
                "Check that the checkpoint and encoder were uploaded together."
            )
        return directory

    def _text_predictor(self) -> Any:
        if self._text_module is None:
            # Load the predictor shipped beside this package. Importing the
            # generic top-level name "predict_text" can accidentally select a
            # different file from the user's current working directory.
            predictor_path = Path(__file__).resolve().parent.parent / "predict_text.py"
            if not predictor_path.is_file():
                raise ImportError(
                    "The QCeNN-Laya package is missing its bundled predict_text.py. "
                    "Reinstall the complete public package from "
                    "qcenn_laya_hf_update."
                )
            spec = importlib.util.spec_from_file_location(
                "_qcenn_laya_predict_text", predictor_path
            )
            if spec is None or spec.loader is None:
                raise ImportError(
                    f"Could not load the bundled text predictor: {predictor_path}"
                )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._text_module = module
        return self._text_module

    @staticmethod
    def _text_question_specs(
        questions: Mapping[str, Any] | None,
        task: str | None,
    ) -> dict[str, str]:
        if task is not None:
            if questions is not None:
                raise ValueError("Pass either task=... or questions=..., not both.")
            specs = {"classification": task}
        else:
            if not isinstance(questions, Mapping) or not questions:
                raise ValueError(
                    "Text prediction requires task='ag'/'bank' or a non-empty "
                    "questions mapping such as {'topic': 'ag', 'intent': 'bank'}."
                )
            specs = {}
            for name, spec in questions.items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("Question names must be non-empty strings.")
                if isinstance(spec, str):
                    selected_task = spec
                elif isinstance(spec, Mapping) and set(spec) == {"task"}:
                    selected_task = spec["task"]
                else:
                    raise ValueError(
                        "Text questions must map names to 'ag' or 'bank' "
                        "(or {'task': 'ag'/'bank'}). Custom instructions and "
                        "criteria are not part of these fixed classifiers."
                    )
                if selected_task not in ("ag", "bank"):
                    raise ValueError(
                        f"Unsupported text task {selected_task!r}; use 'ag' or 'bank'."
                    )
                specs[name] = selected_task
        for selected_task in specs.values():
            if selected_task not in ("ag", "bank"):
                raise ValueError(
                    f"Unsupported text task {selected_task!r}; use 'ag' or 'bank'."
                )
        return specs

    def _predict_text(
        self,
        text: str,
        specs: dict[str, str],
    ) -> dict[str, Any]:
        if not text.strip():
            raise ValueError("Input text must not be empty.")
        if self.qubits not in (7, 8):
            raise ValueError("Text checkpoints are available only at 7 and 8 qubits.")

        predictor = self._text_predictor()
        task_results: dict[str, tuple[dict[str, Any], dict[str, Any], list[str]]] = {}
        answers: dict[str, Any] = {}
        resources: dict[str, Any] = {}

        for index, (question_name, task) in enumerate(specs.items()):
            if task not in task_results:
                model_dir = self._ensure_text_run(task)
                if task == "ag":
                    model = predictor.load_checkpoint(model_dir / "ag.npz", self.qubits)
                    if len(model["reflections"]) != 4:
                        raise ValueError("AG News checkpoint must contain four classes.")
                    states = predictor.ag_features([text], model_dir, model, self.qubits)
                    labels = list(predictor.AG_LABELS)
                else:
                    model = predictor.load_checkpoint(
                        model_dir / "bank-hash.npz", self.qubits
                    )
                    if len(model["reflections"]) != 77:
                        raise ValueError("Banking77 checkpoint must contain 77 classes.")
                    states = predictor.bank_features([text], model, self.qubits)
                    labels = list(predictor.BANK_LABELS)
                circuit_resources, predictions = predictor.sample_batch(
                    states,
                    model["reflections"],
                    self.qubits,
                    self.shots,
                    self.seed + index,
                )
                task_results[task] = (model, predictions[0], labels)
                resources[task] = circuit_resources

            model, prediction, labels = task_results[task]
            class_id = prediction["predicted_class_id"]
            label = labels[class_id] if class_id is not None else None
            counts = prediction["counts"]
            ideal = prediction["ideal_probabilities"]
            answers[question_name] = {
                "task": task,
                "class_id": class_id,
                "label": label,
                "value": label,
                "choice": label,
                "tie": bool(prediction["tie"]),
                "sampled_confidence": prediction["sampled_confidence"],
                "shots": self.shots,
                "counts": dict(zip(labels, counts, strict=True)),
                "ideal_probabilities": dict(zip(labels, ideal, strict=True)),
                "text": text,
            }

        return {
            "answers": answers,
            "routing": {
                "model": self.repo_id,
                "mode": "text_classification",
                "qubits": self.qubits,
                "shots_per_input": self.shots,
                "backend": TEXT_BACKEND,
            },
            "resources": resources,
        }

    @staticmethod
    def _customer_text_state(
        text: str,
        customer_context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the released customer_service schema around a plain text message.

        The account profile is a documented neutral baseline, not inferred
        customer metadata. Callers can override it with customer_context.
        """
        if not text.strip():
            raise ValueError("Customer message must not be empty.")
        account = {
            "tier": "standard",
            "prior_tickets_90d": 0,
            "tenure_months": 12,
            "lifetime_value_usd": 1200,
            "seats": 5,
        }
        if customer_context is not None:
            if not isinstance(customer_context, Mapping):
                raise TypeError("customer_context must be a mapping.")
            unknown = set(customer_context) - set(account)
            if unknown:
                raise ValueError(
                    "Unsupported customer_context field(s): "
                    + ", ".join(sorted(unknown))
                )
            account.update(customer_context)
        return {
            "account": account,
            "thread": [{"role": "customer", "text": text}],
        }

    @staticmethod
    def _choice_destination(
        model_label: str,
        criteria: Mapping[str, Any] | None,
    ) -> str | None:
        """Map fixed customer-service categories to caller-facing choice labels.

        Criteria descriptions are used only for deterministic label mapping;
        they are not embedded, interpreted as prompts or used to retrain gates.
        """
        if criteria is None:
            return model_label
        descriptions = {
            str(key): f"{key} {value}".lower()
            for key, value in criteria.items()
        }
        if not descriptions:
            raise ValueError("choice criteria must not be empty.")

        if model_label in descriptions:
            return model_label

        terms_by_class = {
            "billing": {
                "billing", "bill", "invoice", "invoices", "payment",
                "payments", "refund", "refunds", "charge", "charges",
                "charged", "transaction",
            },
            "refund": {
                "refund", "refunds", "reimburse", "reimbursement",
                "payment", "payments", "charge", "charged", "invoice",
            },
            "technical": {
                "technical", "bug", "bugs", "outage", "outages", "system",
                "systems", "error", "errors", "software", "app", "server",
                "crash", "broken", "connectivity",
            },
            "account": {
                "account", "accounts", "profile", "password", "login",
                "identity", "access",
            },
            "delivery": {
                "delivery", "shipping", "parcel", "package", "courier",
                "order", "orders", "tracking",
            },
        }
        model_terms = terms_by_class.get(model_label, set())
        scored: list[tuple[int, str]] = []
        for key, description in descriptions.items():
            description_terms = set(re.findall(r"[a-z]+", description))
            overlap = len(model_terms & description_terms)
            if overlap:
                scored.append((overlap, key))
        if scored:
            # Stable tie-breaking follows the caller's criteria insertion order.
            return max(scored, key=lambda item: item[0])[1]

        if model_label in {"account", "delivery"}:
            for key, description in descriptions.items():
                if key.lower() == "other" or "everything else" in description:
                    return key
        return None

    @staticmethod
    def _score_bucket(raw_score: int, criteria: Sequence[str] | None) -> tuple[int, str | None]:
        if criteria is None:
            return raw_score, None
        if isinstance(criteria, (str, bytes)) or len(criteria) < 2:
            raise ValueError("score criteria must be a list with at least two levels.")
        if raw_score not in (0, 1, 2, 3):
            raise ValueError(f"Unexpected trained urgency score: {raw_score}.")
        index = min(len(criteria) - 1, (raw_score * (len(criteria) - 1) + 1) // 3)
        return index, str(criteria[index])

    def _predict_laya_compatible(
        self,
        text: str,
        questions: Mapping[str, Any],
        customer_context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compatibility surface for the Laya choice/score/noul call pattern.

        This adapter maps only to the released customer_service checkpoints:
        category, urgency and churn_risk. It does not create arbitrary
        classifiers from question instructions or criteria.
        """
        if not isinstance(questions, Mapping) or not questions:
            raise ValueError("questions must be a non-empty mapping.")

        supported = {
            "department": ("choice", "category"),
            "urgency": ("score", "urgency"),
            "churn_risk": ("noul", "churn_risk"),
        }
        requested: list[str] = []
        normalized: dict[str, Mapping[str, Any]] = {}
        for name, spec in questions.items():
            if name not in supported:
                raise ValueError(
                    f"Unsupported compatibility question {name!r}. "
                    "This adapter currently supports department, urgency and churn_risk."
                )
            if not isinstance(spec, Mapping):
                raise TypeError(f"Question {name!r} must be a mapping.")
            expected_type, trained_question = supported[name]
            if spec.get("type") != expected_type:
                raise ValueError(
                    f"Question {name!r} must use type={expected_type!r} "
                    f"for the released {trained_question!r} checkpoint."
                )
            extra = set(spec) - {"type", "instructions", "criteria"}
            if extra:
                raise ValueError(
                    f"Unsupported field(s) for {name!r}: {', '.join(sorted(extra))}"
                )
            if "instructions" in spec and not isinstance(spec["instructions"], str):
                raise TypeError(f"Question {name!r} instructions must be a string.")
            if name == "department":
                criteria = spec.get("criteria")
                if criteria is not None and not isinstance(criteria, Mapping):
                    raise TypeError("department criteria must be a mapping of label to description.")
            elif name == "urgency":
                criteria = spec.get("criteria")
                if criteria is not None and (
                    not isinstance(criteria, Sequence)
                    or isinstance(criteria, (str, bytes))
                ):
                    raise TypeError("urgency criteria must be a list of ordinal levels.")
            elif name == "churn_risk" and "criteria" in spec:
                raise ValueError(
                    "churn_risk uses the trained ordinal risk scale; custom criteria "
                    "cannot redefine its meaning."
                )
            normalized[name] = spec
            if trained_question not in requested:
                requested.append(trained_question)

        state = self._customer_text_state(text, customer_context)
        raw = self._predict_typed(state, "customer_service", requested)
        raw_answers = raw["answers"]
        answers: dict[str, Any] = {}

        if "department" in normalized:
            spec = normalized["department"]
            criteria = spec.get("criteria")
            source = raw_answers["category"]
            choice = self._choice_destination(source["label"], criteria)
            mapped_probabilities: dict[str, float] = {}
            mapped_counts: dict[str, int] = {}
            for model_label, probability in source["sampled_probabilities"].items():
                destination = self._choice_destination(model_label, criteria)
                if destination is not None:
                    mapped_probabilities[destination] = (
                        mapped_probabilities.get(destination, 0.0) + probability
                    )
            for model_label, count in source["counts"].items():
                destination = self._choice_destination(model_label, criteria)
                if destination is not None:
                    mapped_counts[destination] = mapped_counts.get(destination, 0) + count
            answers["department"] = {
                "type": "choice",
                "choice": choice,
                "value": choice,
                "underlying_question": "category",
                "underlying_label": source["label"],
                "sampled_confidence": mapped_probabilities.get(choice) if choice else None,
                "sampled_probabilities": mapped_probabilities,
                "counts": mapped_counts,
                "shots": source["shots"],
            }

        if "urgency" in normalized:
            spec = normalized["urgency"]
            criteria = spec.get("criteria")
            source = raw_answers["urgency"]
            raw_score = source["score"]
            if raw_score is None:
                score, level = None, None
            else:
                score, level = self._score_bucket(int(raw_score), criteria)
            mapped_probabilities: dict[str, float] = {}
            if criteria is not None:
                for raw_label, probability in source["sampled_probabilities"].items():
                    index, label = self._score_bucket(int(raw_label), criteria)
                    assert label is not None
                    mapped_probabilities[label] = mapped_probabilities.get(label, 0.0) + probability
            else:
                mapped_probabilities = dict(source["sampled_probabilities"])
            answers["urgency"] = {
                "type": "score",
                "score": score,
                "label": level,
                "raw_score": raw_score,
                "sampled_confidence": source["sampled_confidence"],
                "sampled_probabilities": mapped_probabilities,
                "shots": source["shots"],
            }

        if "churn_risk" in normalized:
            source = raw_answers["churn_risk"]
            high_risk_probability = sum(
                probability
                for label, probability in source["sampled_probabilities"].items()
                if int(label) >= 2
            )
            answers["churn_risk"] = {
                "type": "noul",
                "noul": high_risk_probability,
                "score": source["score"],
                "sampled_probabilities": source["sampled_probabilities"],
                "noul_definition": "P(trained churn_risk score >= 2)",
                "shots": source["shots"],
            }

        return {
            "answers": answers,
            "routing": {
                "model": self.repo_id,
                "mode": "laya_compatible_customer_service",
                "workflow": "customer_service",
                "qubits": self.qubits,
                "backend": raw["routing"]["backend"],
                "shots_per_question": raw["routing"]["shots_per_question"],
            },
            "resources": raw["resources"],
            "compatibility": {
                "instructions_interpreted": False,
                "criteria_usage": (
                    "Criteria descriptions map the fixed trained labels to caller-facing "
                    "choice/score labels; they do not alter the quantum model."
                ),
                "account_context": (
                    "caller_supplied"
                    if customer_context is not None
                    else "neutral_default_profile"
                ),
                "noul_definition": (
                    "For churn_risk, noul is the sampled probability mass on trained "
                    "risk scores 2 and 3, not a separately trained binary yes/no head."
                ),
            },
        }

    def _ensure_typed_bundle(self) -> Path:
        if self._typed_root is None:
            width = self.qubits
            patterns = [
                "laya-v090/predict.py",
                "laya-v090/model.py",
                "laya-v090/circuit.py",
                "laya-v090/schemas.json",
                f"laya-v090/verified/w{width}/models/soft.json",
            ]
            if self.typed_model_dir is not None:
                root = self.typed_model_dir
            else:
                snapshot = self._snapshot(patterns)
                root = snapshot / "laya-v090"
            required = [
                root / "predict.py",
                root / "model.py",
                root / "circuit.py",
                root / "schemas.json",
                root / "verified" / f"w{width}" / "models" / "soft.json",
            ]
            missing = [str(path) for path in required if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    "The Typed Decisions release is incomplete: " + ", ".join(missing)
                )
            self._typed_root = root
            self._schemas = json.loads(
                (root / "schemas.json").read_text(encoding="utf-8")
            )
        return self._typed_root

    @staticmethod
    def _ordered_counts(
        raw_counts: Mapping[str, Any] | Sequence[Any],
        labels: Sequence[str],
    ) -> list[int]:
        """Normalize the released label-to-count JSON object to schema order."""
        if isinstance(raw_counts, Mapping):
            return [int(raw_counts.get(label, 0)) for label in labels]
        return [int(value) for value in raw_counts]

    @staticmethod
    def _typed_value(label: str | None) -> Any:
        if label is None:
            return None
        if label == "true":
            return True
        if label == "false":
            return False
        if label.isdigit():
            return int(label)
        return label

    def _predict_typed(
        self,
        state: Mapping[str, Any],
        workflow: str,
        questions: Sequence[str],
    ) -> dict[str, Any]:
        if not isinstance(workflow, str) or not workflow:
            raise ValueError("workflow must be a non-empty string.")
        if not questions:
            raise ValueError("Provide at least one fixed question name.")
        if any(not isinstance(question, str) for question in questions):
            raise TypeError("Typed Decisions questions must be strings.")

        root = self._ensure_typed_bundle()
        assert self._schemas is not None
        available = self._schemas.get(workflow)
        if available is None:
            raise ValueError(
                f"Unknown workflow {workflow!r}. Available workflows: "
                + ", ".join(sorted(self._schemas))
            )
        unknown = [question for question in questions if question not in available]
        if unknown:
            raise ValueError(
                f"Unknown question(s) for {workflow}: {unknown}. Available: "
                + ", ".join(sorted(available))
            )

        answers: dict[str, Any] = {}
        resources: dict[str, Any] = {}
        with tempfile.TemporaryDirectory(prefix="qcenn-laya-router-") as temp_dir:
            request_path = Path(temp_dir) / "request.json"
            request_path.write_text(
                json.dumps(
                    {"workflow": workflow, "question": "", "state": state},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            for index, question in enumerate(questions):
                request = {
                    "workflow": workflow,
                    "question": question,
                    "state": state,
                }
                request_path.write_text(
                    json.dumps(request, ensure_ascii=False),
                    encoding="utf-8",
                )
                command = [
                    sys.executable,
                    str(root / "predict.py"),
                    str(request_path),
                    "--width",
                    str(self.qubits),
                    "--root",
                    str(root / "verified"),
                    "--seed",
                    str(self.seed + index),
                ]
                # The upstream inference files use sibling imports
                # (from model import ... and from circuit import ...).
                # Explicitly expose the bundle root: this also works when the
                # package is installed editable or the Hub snapshot uses symlinks.
                child_env = os.environ.copy()
                existing_pythonpath = child_env.get("PYTHONPATH", "")
                pythonpath_entries = [str(root.resolve())]
                if existing_pythonpath:
                    pythonpath_entries.extend(
                        entry for entry in existing_pythonpath.split(os.pathsep)
                        if entry and Path(entry).resolve() != root.resolve()
                    )
                child_env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
                completed = subprocess.run(
                    command,
                    cwd=str(root.resolve()),
                    env=child_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if completed.returncode != 0:
                    detail = (completed.stderr or completed.stdout).strip()
                    raise RuntimeError(
                        f"Typed Decisions inference failed for "
                        f"{workflow}/{question}:\n{detail[-4000:]}"
                    )
                try:
                    output = json.loads(completed.stdout)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Typed Decisions returned invalid JSON for {question}."
                    ) from exc

                labels = list(available[question])
                label = output.get("prediction")
                class_id = labels.index(label) if label in labels else None
                counts = self._ordered_counts(output.get("counts", {}), labels)
                total = sum(counts)
                tie = label is None
                sampled_probabilities = (
                    dict(zip(labels, [value / total for value in counts], strict=True))
                    if total
                    else {}
                )
                answer = {
                    "class_id": class_id,
                    "label": label,
                    "value": self._typed_value(label),
                    "tie": tie,
                    "sampled_confidence": (
                        None if tie or total == 0 else max(counts) / total
                    ),
                    "shots": total,
                    "counts": dict(zip(labels, counts, strict=True)),
                    "sampled_probabilities": sampled_probabilities,
                }
                if labels == ["false", "true"]:
                    answer["choice"] = self._typed_value(label)
                    answer["noul"] = sampled_probabilities.get("true")
                elif all(value.isdigit() for value in labels):
                    answer["score"] = self._typed_value(label)
                else:
                    answer["choice"] = label
                answers[question] = answer
                resources[question] = {
                    "qubits": output.get("width"),
                    "depth": output.get("depth"),
                    "operations": output.get("ops"),
                    "backend": output.get("simulator", TYPED_BACKEND),
                }

        return {
            "answers": answers,
            "routing": {
                "model": self.repo_id,
                "mode": "typed_decisions",
                "workflow": workflow,
                "qubits": self.qubits,
                "backend": TYPED_BACKEND,
                "shots_per_question": 4096,
            },
            "resources": resources,
        }

    def predict(
        self,
        state: str | Mapping[str, Any],
        questions: Mapping[str, Any] | Sequence[str] | None = None,
        *,
        task: str | None = None,
        workflow: str | None = None,
        customer_context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run one or more released fixed classifiers against an input.

        Text example:
            router.predict("A new trade deal was announced.", task="ag")

        Multiple text tasks:
            router.predict(text, questions={"topic": "ag", "intent": "bank"})

        Structured example:
            router.predict(state_dict, workflow="customer_service",
                           questions=["category", "urgency", "churn_risk"])

        Laya-compatible example:
            router.predict(message, {
                "department": {"type": "choice", "criteria": {...}},
                "urgency": {"type": "score", "criteria": [...]},
                "churn_risk": {"type": "noul"},
            })
        """
        if (
            workflow is None
            and isinstance(state, str)
            and isinstance(questions, Mapping)
            and any(
                isinstance(spec, Mapping) and "type" in spec
                for spec in questions.values()
            )
        ):
            if task is not None:
                raise ValueError("Do not combine task=... with Laya-compatible questions.")
            return self._predict_laya_compatible(
                state,
                questions,
                customer_context=customer_context,
            )
        if customer_context is not None:
            raise ValueError(
                "customer_context is available only with Laya-compatible customer-service questions."
            )
        if workflow is not None:
            if task is not None:
                raise ValueError("Do not combine workflow=... with task=....")
            if not isinstance(state, Mapping):
                raise TypeError(
                    "Typed Decisions requires a structured state dictionary, "
                    "not a plain text string."
                )
            if not isinstance(questions, Sequence) or isinstance(
                questions, (str, bytes, Mapping)
            ):
                raise TypeError(
                    "For a workflow, questions must be a list of fixed question names."
                )
            return self._predict_typed(state, workflow, questions)

        if not isinstance(state, str):
            raise TypeError(
                "Text classification expects a string. For structured decisions, "
                "pass a state dictionary and workflow=...."
            )
        specs = self._text_question_specs(
            questions if isinstance(questions, Mapping) else None,
            task,
        )
        return self._predict_text(state, specs)
