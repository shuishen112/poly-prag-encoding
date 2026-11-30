"""Compare fixed router-learning-rate runs without changing model execution.

The first --run is the baseline. This tool uses only the standard library and
stored artifacts: it never loads a model, samples a random number, or trains.
Lower routing entropy measures sharper gates, not better QA or useful routing.
"""

import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import re
import statistics

from .data import score_answer, summarize_predictions


METHOD = "poly2cr"
IGNORED_RUN_METADATA = {
    "output_dir",
    "started_at",
    "repository_status",
    "tracked_diff_sha256",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot summarize an empty collection")
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def entropy(probabilities):
    return -sum(p * math.log(p) for p in probabilities if p > 0)


def normalized_config(config):
    """Remove only the intended router LR and non-experimental run metadata."""
    result = {
        key: value
        for key, value in config.items()
        if key not in IGNORED_RUN_METADATA and key != "router_lr"
    }
    groups = dict(result.get("poly2cr_optimizer_groups") or {})
    if "router_lr" not in groups:
        raise ValueError("Run config lacks resolved poly2cr router learning rate")
    groups.pop("router_lr")
    result["poly2cr_optimizer_groups"] = groups
    if not result.get("source_sha256"):
        raise ValueError("Run config lacks training source SHA256 records")
    return result


def prediction_identity(row):
    return {
        key: row[key]
        for key in ("doc_id", "question_id", "kind", "question", "answers")
    }


def load_predictions(path):
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Predictions must be a nonempty list: {path}")
    ids = []
    for row in rows:
        prediction_identity(row)
        ids.append(row["question_id"])
        recomputed = score_answer(row["prediction"], row["answers"])
        for metric in ("em", "f1"):
            if not math.isclose(
                recomputed[metric], row[metric], abs_tol=1e-12, rel_tol=1e-12
            ):
                raise ValueError(f"Stored {metric} disagrees for {row['question_id']}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Prediction question IDs are not unique: {path}")
    return rows


def validate_metrics(metrics, predictions, config=None):
    recomputed = summarize_predictions(predictions)
    for section in ("overall", "by_document", "by_kind"):
        expected, recorded = recomputed[section], metrics[section]
        if section == "overall":
            expected, recorded = {"overall": expected}, {"overall": recorded}
        if set(expected) != set(recorded):
            raise ValueError(f"Stored metric groups disagree in {section}")
        for key, values in expected.items():
            for metric, value in values.items():
                if not math.isclose(
                    value, recorded[key][metric], abs_tol=1e-12, rel_tol=1e-12
                ):
                    raise ValueError(
                        f"Stored metric disagrees: {section}/{key}/{metric}"
                    )
    if config is not None:
        epochs = config["epochs"]
        sequences = config["training_sequences"]
        if len(metrics["train_log"]) != epochs:
            raise ValueError("Training log does not contain every configured epoch")
        if metrics["training_sequences_seen"] != epochs * sequences:
            raise ValueError("Training sequence exposure differs from configuration")
        if (
            metrics["training_tokens_seen"]
            != epochs * config["training_tokens_per_epoch"]
        ):
            raise ValueError("Training token exposure differs from configuration")
        if metrics["train_log"][-1]["optimizer_steps"] != epochs * sequences:
            raise ValueError("Optimizer-step count differs from batch-one protocol")
        if metrics["overall"]["n"] != config["evaluation_questions"]:
            raise ValueError("Evaluation question count differs from configuration")
    return recomputed


def summarize_routing(routing):
    """Normalize only entropy distributions; q uses the actual stored weights."""
    selectors = routing.get("selectors")
    if not isinstance(selectors, dict) or not selectors:
        raise ValueError("Routing artifact lacks per-selector document weights")
    layer_names = sorted(selectors)
    documents = sorted(selectors[layer_names[0]])
    if not documents:
        raise ValueError("Routing artifact contains no documents")
    experts = list(selectors[layer_names[0]][documents[0]])
    if len(experts) != 2:
        raise ValueError("This diagnostic requires exactly two Poly skills")
    probabilities = []
    actual_weights = []
    qs = []
    q_by_doc = {document: [] for document in documents}
    top1 = Counter({experts[0]: 0, experts[1]: 0, "tie": 0})
    layer_stats = {}
    sum_errors = []
    for layer in layer_names:
        if sorted(selectors[layer]) != documents:
            raise ValueError("All selectors must route the same document IDs")
        distributions = []
        layer_weights = []
        layer_q = []
        for document in documents:
            record = selectors[layer][document]
            if set(record) != set(experts):
                raise ValueError("Every selector must use the same skill names")
            weights = [record[expert] for expert in experts]
            if any(not math.isfinite(p) or p < 0 for p in weights):
                raise ValueError("Routing weights must be finite and nonnegative")
            total = sum(weights)
            if total <= 0 or abs(total - 1) > 1e-5:
                raise ValueError("Routing weights must sum approximately to one")
            normalized = [p / total for p in weights]
            q = weights[0] - weights[1]
            probabilities.append(normalized)
            distributions.append(normalized)
            actual_weights.extend(weights)
            layer_weights.append(weights)
            qs.append(q)
            layer_q.append(q)
            q_by_doc[document].append(q)
            sum_errors.append(abs(total - 1))
            preferred = (
                "tie" if abs(q) <= 1e-12 else (experts[0] if q > 0 else experts[1])
            )
            top1[preferred] += 1
        means = [
            statistics.mean(weights[index] for weights in distributions)
            for index in range(2)
        ]
        mean_entropy = statistics.mean(entropy(p) for p in distributions)
        js = max(0.0, (entropy(means) - mean_entropy) / math.log(2))
        layer_stats[layer] = {
            "mean_normalized_entropy": mean_entropy / math.log(2),
            "document_weight_std": {
                expert: statistics.pstdev(w[index] for w in layer_weights)
                for index, expert in enumerate(experts)
            },
            "document_q_std": statistics.pstdev(layer_q),
            "normalized_document_JS_vs_layer_mean": js,
            "mean_q": statistics.mean(layer_q),
            "mean_abs_q": statistics.mean(abs(q) for q in layer_q),
        }
    abs_q = [abs(q) for q in qs]
    pairwise = [
        math.sqrt(
            statistics.mean(
                (a - b) ** 2 for a, b in zip(q_by_doc[first], q_by_doc[second])
            )
        )
        for first, second in itertools.combinations(documents, 2)
    ]
    return {
        "selectors": len(layer_names),
        "documents": len(documents),
        "vectors": len(qs),
        "skill_names": experts,
        "minimum_weight": min(actual_weights),
        "maximum_weight": max(actual_weights),
        "maximum_weight_sum_error": max(sum_errors),
        "mean_normalized_entropy": statistics.mean(
            entropy(p) / math.log(2) for p in probabilities
        ),
        "mean_abs_q": statistics.mean(abs_q),
        "p95_abs_q": percentile(abs_q, 0.95),
        "max_abs_q": max(abs_q),
        "mean_per_layer_document_weight_std": statistics.mean(
            value
            for layer in layer_stats.values()
            for value in layer["document_weight_std"].values()
        ),
        "mean_normalized_document_JS_vs_layer_mean": statistics.mean(
            layer["normalized_document_JS_vs_layer_mean"]
            for layer in layer_stats.values()
        ),
        "mean_pairwise_document_q_rms_distance": statistics.mean(pairwise)
        if pairwise
        else 0.0,
        "top1_preferences_across_document_layers": dict(top1),
        "per_document": {
            document: {
                "selector_count": len(values),
                "mean_q": statistics.mean(values),
                "mean_abs_q": statistics.mean(abs(q) for q in values),
                "q_vector_rms": math.sqrt(statistics.mean(q * q for q in values)),
                "q_vector_l2": math.sqrt(sum(q * q for q in values)),
                "p95_abs_q": percentile([abs(q) for q in values], 0.95),
            }
            for document, values in q_by_doc.items()
        },
        "per_layer": layer_stats,
        "interpretation": (
            "Entropy describes gate sharpness. Document JS/std/distances describe "
            "variation across known document IDs. Neither alone demonstrates useful "
            "routing or causes improved QA. q signs use each layer's own residual "
            "basis; mean signed q across layers can cancel and is not a topic label."
        ),
    }


def load_run(label, path):
    config = read_json(path / "config.json")
    if config.get("methods") != [METHOD] or config.get("freeze_specialization"):
        raise ValueError(f"{label}: expected an unfrozen, single-method {METHOD} run")
    metrics = read_json(path / METHOD / "metrics.json")
    predictions = load_predictions(path / METHOD / "predictions.json")
    qa = validate_metrics(metrics, predictions, config)
    routing = summarize_routing(read_json(path / METHOD / "routing.json"))
    expected_documents = sorted({row["doc_id"] for row in predictions})
    if sorted(routing["per_document"]) != expected_documents:
        raise ValueError(f"{label}: routed documents differ from evaluated documents")
    return {
        "label": label,
        "path": str(path.resolve()),
        "config": config,
        "metrics": metrics,
        "qa": qa,
        "predictions": predictions,
        "routing": routing,
        "initialization": read_json(path / METHOD / "initialization.json"),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=DIR")
    parser.add_argument("--shared-results", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    runs = []
    labels = set()
    for value in args.run:
        if "=" not in value:
            raise ValueError("Each --run must have the form LABEL=DIR")
        label, path = value.split("=", 1)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", label) or label in labels:
            raise ValueError(
                "Run labels must be unique letters/digits/underscore/hyphen"
            )
        labels.add(label)
        runs.append(load_run(label, Path(path)))
    baseline = runs[0]
    baseline_config = normalized_config(baseline["config"])
    identities = [prediction_identity(row) for row in baseline["predictions"]]
    summary = {
        "baseline": baseline["label"],
        "scope": "Stored-artifact comparison of predeclared router learning rates; no model execution or hyperparameter selection",
        "validation": {
            "only_router_learning_rate_differs": True,
            "training_sources_identical": True,
            "initialization_records_identical": True,
            "question_records_identical": True,
        },
        "runs": {},
    }
    for run in runs:
        normalized = normalized_config(run["config"])
        if normalized != baseline_config:
            changed = sorted(
                key
                for key in set(normalized) | set(baseline_config)
                if normalized.get(key) != baseline_config.get(key)
            )
            raise ValueError(
                f"{run['label']}: non-router configuration differs: {changed}"
            )
        if run["initialization"] != baseline["initialization"]:
            raise ValueError(f"{run['label']}: initialization records differ")
        if [prediction_identity(row) for row in run["predictions"]] != identities:
            raise ValueError(f"{run['label']}: evaluated question records differ")
        metrics = run["metrics"]
        predictions = run["predictions"]
        summary["runs"][run["label"]] = {
            "path": run["path"],
            "resolved_router_lr": run["config"]["poly2cr_optimizer_groups"][
                "router_lr"
            ],
            "qa": run["qa"],
            "routing": run["routing"],
            "total_parameters": metrics["total_parameters"],
            "checkpoint_bytes": metrics["checkpoint_bytes"],
            "training_sequences_seen": metrics["training_sequences_seen"],
            "training_tokens_seen": metrics["training_tokens_seen"],
            "optimizer_steps": metrics["train_log"][-1]["optimizer_steps"],
            "final_training_loss": metrics["train_log"][-1]["mean_full_sequence_loss"],
            "score_changes_vs_baseline": {
                "em_delta": run["qa"]["overall"]["em"]
                - baseline["qa"]["overall"]["em"],
                "f1_delta": run["qa"]["overall"]["f1"]
                - baseline["qa"]["overall"]["f1"],
                "newly_exact_correct": sum(
                    candidate["em"] > reference["em"]
                    for candidate, reference in zip(
                        predictions, baseline["predictions"]
                    )
                ),
                "lost_exact_correct": sum(
                    candidate["em"] < reference["em"]
                    for candidate, reference in zip(
                        predictions, baseline["predictions"]
                    )
                ),
                "raw_prediction_changes": sum(
                    candidate["prediction"] != reference["prediction"]
                    for candidate, reference in zip(
                        predictions, baseline["predictions"]
                    )
                ),
            },
        }
    case_rows = []
    for index, identity in enumerate(identities):
        row = {**identity, "methods": {}}
        for run in runs:
            candidate = run["predictions"][index]
            row["methods"][run["label"]] = {
                key: candidate[key] for key in ("prediction", "em", "f1")
            }
        case_rows.append(row)
    if args.shared_results is not None:
        shared_path = args.shared_results
        if not (shared_path / "metrics.json").is_file():
            shared_path = shared_path / "shared"
        metrics = read_json(shared_path / "metrics.json")
        predictions = load_predictions(shared_path / "predictions.json")
        qa = validate_metrics(metrics, predictions)
        if [prediction_identity(row) for row in predictions] != identities:
            raise ValueError("Shared results evaluate different question records")
        for field in ("training_sequences_seen", "training_tokens_seen"):
            if metrics[field] != baseline["metrics"][field]:
                raise ValueError(f"Shared training exposure differs: {field}")
        summary["shared_reference"] = {
            "path": str(shared_path.resolve()),
            "qa": qa,
            "total_parameters": metrics["total_parameters"],
            "checkpoint_bytes": metrics["checkpoint_bytes"],
            "scope": "Same-question shared reference; its architecture intentionally differs",
        }
        for row, candidate in zip(case_rows, predictions):
            row["methods"]["shared_reference"] = {
                key: candidate[key] for key in ("prediction", "em", "f1")
            }
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "summary.json", summary)
    write_json(args.output_dir / "case_comparison.json", case_rows)
    print(
        json.dumps(
            {
                label: {
                    "router_lr": value["resolved_router_lr"],
                    **value["qa"]["overall"],
                    "mean_abs_q": value["routing"]["mean_abs_q"],
                    "mean_normalized_entropy": value["routing"][
                        "mean_normalized_entropy"
                    ],
                    "document_JS": value["routing"][
                        "mean_normalized_document_JS_vs_layer_mean"
                    ],
                }
                for label, value in summary["runs"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
