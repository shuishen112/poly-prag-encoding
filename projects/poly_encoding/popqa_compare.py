"""Pair saved author-scored PopQA predictions and write a reproducible report.

This module uses only the standard library.  It aggregates the per-question
scores already produced by the official evaluator; it deliberately does not
implement a second answer extractor or text scorer.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random


PAPER_URL = "https://arxiv.org/html/2501.15915v1"
OFFICIAL_URL = "https://github.com/oneal2000/PRAG"
BASELINE_PARAMETERS_PER_OCCURRENCE = 1_763_328
PAPER_F1 = {"prag": 0.1885, "combine": 0.2261}


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _score(value, name, *, binary=False):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a numeric score, not a boolean")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric") from error
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    if binary and number not in (0.0, 1.0):
        raise ValueError(f"{name} must be binary exact match")
    return number


def _validate_predictions(predictions, expected_questions, label):
    if not isinstance(predictions, list) or len(predictions) != expected_questions:
        raise ValueError(f"{label}: expected exactly {expected_questions} predictions")
    for index, row in enumerate(predictions):
        if not isinstance(row, dict):
            raise ValueError(f"{label}[{index}] must be an object")
        if (
            isinstance(row.get("test_id"), bool)
            or not isinstance(row.get("test_id"), int)
            or row["test_id"] != index
        ):
            raise ValueError(f"{label}[{index}].test_id must equal its ordered index")
        for key in ("question", "text", "eval_predict"):
            if not isinstance(row.get(key), str):
                raise ValueError(f"{label}[{index}].{key} must be a string")
        if not row["question"].strip():
            raise ValueError(f"{label}[{index}].question must be nonempty")
        answers = row.get("answer")
        if isinstance(answers, str):
            valid_answers = bool(answers.strip())
        else:
            valid_answers = (
                isinstance(answers, list)
                and bool(answers)
                and all(isinstance(answer, str) and answer.strip() for answer in answers)
            )
        if not valid_answers:
            raise ValueError(f"{label}[{index}].answer must contain accepted aliases")
        em = _score(row.get("em"), f"{label}[{index}].em", binary=True)
        f1 = _score(row.get("f1"), f"{label}[{index}].f1")
        if em == 1.0 and f1 != 1.0:
            raise ValueError(f"{label}[{index}] has EM=1 but F1 differs from 1")


def _percentile(ordered, quantile):
    position = (len(ordered) - 1) * quantile
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _interpretation(mean, interval, metric):
    if mean > 0:
        observation = f"Poly has a higher observed {metric}"
    elif mean < 0:
        observation = f"Poly has a lower observed {metric}"
    else:
        observation = f"Poly and local P-RAG have the same observed {metric}"
    if interval[0] <= 0 <= interval[1]:
        uncertainty = "the paired 95% bootstrap interval includes zero"
    elif interval[0] > 0:
        uncertainty = "the paired 95% bootstrap interval is entirely positive"
    else:
        uncertainty = "the paired 95% bootstrap interval is entirely negative"
    return f"{observation}; {uncertainty}."


def compare_predictions(
    official,
    poly,
    *,
    expected_questions=300,
    bootstrap_samples=10000,
    seed=42,
):
    """Validate ordered pairs and return ``(summary, all_case_comparisons)``.

    Bootstrap replicates resample question pairs and use the same sampled
    indices for EM and F1.  Their interval concerns the questions in this fixed
    trained run; it does not measure variation across model-training seeds.
    """
    _positive_integer(expected_questions, "expected_questions")
    _positive_integer(bootstrap_samples, "bootstrap_samples")
    _validate_predictions(official, expected_questions, "official")
    _validate_predictions(poly, expected_questions, "poly")
    cases = []
    counts = {"both_correct": 0, "poly_only_correct": 0,
              "official_only_correct": 0, "both_incorrect": 0}
    for index, (baseline_row, poly_row) in enumerate(zip(official, poly)):
        for key in ("test_id", "question", "answer"):
            if baseline_row[key] != poly_row[key]:
                raise ValueError(f"Paired prediction {index} has mismatched {key}")
        pair = {
            label: {
                "text": row["text"],
                "eval_predict": row["eval_predict"],
                "em": float(row["em"]),
                "f1": float(row["f1"]),
            }
            for label, row in (("official", baseline_row), ("poly", poly_row))
        }
        baseline_em, poly_em = pair["official"]["em"], pair["poly"]["em"]
        if baseline_em == poly_em:
            outcome = "both_correct" if poly_em else "both_incorrect"
        else:
            outcome = "poly_only_correct" if poly_em else "official_only_correct"
        counts[outcome] += 1
        cases.append({
            "test_id": index,
            "question": baseline_row["question"],
            "answer": baseline_row["answer"],
            **pair,
            "delta_poly_minus_official": {
                metric: pair["poly"][metric] - pair["official"][metric]
                for metric in ("em", "f1")
            },
            "exact_match_outcome": outcome,
        })
    n = len(cases)
    differences = [
        (row["delta_poly_minus_official"]["em"],
         row["delta_poly_minus_official"]["f1"])
        for row in cases
    ]
    rng = random.Random(seed)
    replicates = {"em": [], "f1": []}
    for _ in range(bootstrap_samples):
        em_total = f1_total = 0.0
        for _ in range(n):
            em_delta, f1_delta = differences[rng.randrange(n)]
            em_total += em_delta
            f1_total += f1_delta
        replicates["em"].append(em_total / n)
        replicates["f1"].append(f1_total / n)
    deltas = {}
    for metric in ("em", "f1"):
        ordered = sorted(replicates[metric])
        interval = [_percentile(ordered, 0.025), _percentile(ordered, 0.975)]
        mean = sum(row["delta_poly_minus_official"][metric] for row in cases) / n
        deltas[metric] = {
            "mean": mean,
            "percentage_points": 100 * mean,
            "paired_bootstrap_95_ci": interval,
            "paired_bootstrap_95_ci_percentage_points": [100 * x for x in interval],
            "interpretation": _interpretation(mean, interval, metric.upper()),
        }
    discordant = counts["poly_only_correct"] + counts["official_only_correct"]
    minority = min(counts["poly_only_correct"], counts["official_only_correct"])
    mcnemar_p = (
        min(1.0, 2 * sum(math.comb(discordant, k) for k in range(minority + 1)) / (1 << discordant))
        if discordant else 1.0
    )
    summary = {
        "n": n,
        "pairing_validation": "Identical ordered test IDs, questions, and answer aliases",
        "score_source": "Aggregate stored per-question scores from the official evaluator; no text re-scoring",
        "official": {
            metric: sum(row["official"][metric] for row in cases) / n
            for metric in ("em", "f1")
        },
        "poly": {
            metric: sum(row["poly"][metric] for row in cases) / n
            for metric in ("em", "f1")
        },
        "delta_poly_minus_official": deltas,
        "bootstrap": {
            "samples": bootstrap_samples, "seed": seed,
            "unit": "question pair", "interval": "95% percentile, linear interpolation",
            "scope": "Question resampling for one trained run; not training-seed variability",
        },
        "exact_match_disagreements": {
            **counts,
            "exact_mcnemar_two_sided_p": mcnemar_p,
            "test_definition": "Two-sided exact Binomial(n=discordant,p=0.5) test",
        },
    }
    return summary, cases


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _validate_poly_metrics(metrics, summary, label):
    if not isinstance(metrics, dict):
        raise ValueError("Poly metrics must be a JSON object")
    if metrics.get("n") != summary["n"]:
        raise ValueError("Poly metrics n differs from paired predictions")
    if metrics.get("method") != label:
        raise ValueError("Poly metrics method differs from --label")
    for metric in ("em", "f1"):
        value = _score(metrics.get(metric), f"poly_metrics.{metric}")
        if not math.isclose(value, summary["poly"][metric], rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Poly aggregate {metric} disagrees with its predictions")
    for key in ("bank_count", "trainable_parameters", "checkpoint_bytes"):
        _positive_integer(metrics.get(key), f"poly_metrics.{key}")


def _report_markdown(comparison):
    n = comparison["n"]
    official, poly = comparison["official"], comparison["poly"]
    storage = comparison["storage"]
    protocol = comparison["poly_protocol"]
    label = comparison["inference_method"]
    deltas = comparison["delta_poly_minus_official"]
    disagreements = comparison["exact_match_disagreements"]
    baseline_mb = storage.get("official_checkpoint_bytes")
    baseline_mb = f"{baseline_mb / 1_000_000:.2f}" if baseline_mb is not None else "Not measured"
    epochs = protocol.get("epochs", "Not recorded")
    dtype = protocol.get("dtype", "Not recorded")
    group_size = protocol.get("group_size", "Not recorded")
    router_lr = protocol.get("router_lr", "Not recorded")
    sample_note = (
        "This report compares 300 ordered PopQA question pairs from the saved runs."
        if n == 300 else
        f"This is an explicitly reduced {n}-question engineering run; it is not the full 300-question evaluation."
    )
    rows = [
        "# Qwen2.5-1.5B PopQA: P-RAG and Common/Residual Poly",
        "",
        f"{sample_note} Inference mode: **`{label}`**. `prag` supplies no article text; `combine` also supplies the cached retrieved passages.",
        "",
        "## QA results",
        "",
        "All scores below are percentages. The paper-reference column is separate from the locally measured columns.",
        "",
        "| Method | Paper PopQA F1 (reference) | Local EM | Local F1 |",
        "| --- | ---: | ---: | ---: |",
        "| Paper P-RAG, Table 1 | 18.85 | — | — |",
        "| Paper Combine Both, Table 1 | 22.61 | — | — |",
        f"| Local independent document LoRAs (`{label}`) | — | {100 * official['em']:.2f} | {100 * official['f1']:.2f} |",
        f"| Local common/residual Poly (`{label}`) | — | {100 * poly['em']:.2f} | {100 * poly['f1']:.2f} |",
        "",
        f"Paper references are from [arXiv:2501.15915v1, Table 1]({PAPER_URL}). A difference from a published number is descriptive and does not by itself establish an exact reproduction or superiority.",
        "",
        "## Paired local comparison",
        "",
        "Differences are **Poly minus local P-RAG**, in percentage points. Each bootstrap replicate resamples question pairs; the same sampled indices are used for EM and F1.",
        "",
        "| Metric | Mean difference | Paired 95% bootstrap interval |",
        "| --- | ---: | ---: |",
    ]
    for metric in ("em", "f1"):
        change = deltas[metric]
        low, high = change["paired_bootstrap_95_ci_percentage_points"]
        rows.append(f"| {metric.upper()} | {change['percentage_points']:+.2f} | [{low:+.2f}, {high:+.2f}] |")
    rows.extend([
        "",
        deltas["f1"]["interpretation"],
        "",
        f"Exact-match disagreements: **{disagreements['poly_only_correct']} gained**, **{disagreements['official_only_correct']} lost**, {disagreements['both_correct']} correct in both, and {disagreements['both_incorrect']} incorrect in both. Two-sided exact McNemar p = {disagreements['exact_mcnemar_two_sided_p']:.6g}.",
        "",
        f"Bootstrap: {comparison['bootstrap']['samples']:,} samples, seed {comparison['bootstrap']['seed']}. These intervals describe question sampling for one trained run; they do not measure variation across training seeds or correct for dependence from shared documents/banks.",
        "",
        "## Adaptation storage",
        "",
        "| Local method | Adaptation parameters | Serialized checkpoint MB |",
        "| --- | ---: | ---: |",
        f"| Independent document LoRAs | {storage['official_adaptation_parameters']:,} | {baseline_mb} |",
        f"| Common/residual Poly | {storage['poly_adaptation_parameters']:,} | {storage['poly_checkpoint_bytes'] / 1_000_000:.2f} |",
        "",
        f"Poly uses **{100 * storage['parameter_reduction_fraction']:.2f}% fewer adaptation parameters**. The independent baseline count is calculated as {BASELINE_PARAMETERS_PER_OCCURRENCE:,} parameters per rank-2 Qwen adapter × {storage['passage_occurrences']} retrieved passage occurrences. This does not deduplicate repeated passages. MB means 1,000,000 bytes, excludes the frozen backbone, and includes saved Poly router state. Baseline checkpoint bytes are omitted unless explicitly supplied.",
        "",
        "## Protocol and interpretation",
        "",
        f"Recorded Poly protocol: epochs **{epochs}**, dtype **{dtype}**, rank **{protocol.get('rank', 'Not recorded')}**, alpha **{protocol.get('alpha', 'Not recorded')}**, group size **{group_size}**, **{storage['bank_count']}** banks, common/residual LR **{protocol.get('lr', 'Not recorded')}**, and router LR **{router_lr}**.",
        "",
        "The primary one-epoch experiment follows the v1 paper's stated budget. The current upstream PopQA shell script specifies two epochs and defaults to `combine`; those are separate protocols. Model weights, cached retrieval/augmentation, prompts, answer extraction, optimizer settings, token exposure, and decoding must match for the local method comparison. Ordered question/alias alignment and Poly aggregate scores are validated by this report; prediction files alone do not prove all training settings match.",
        "",
        "The server run uses the existing PyTorch 2.14 / Blackwell environment rather than the paper's A100 environment. The router learning rate 0.03 was selected in the earlier synthetic case study, before this PopQA evaluation; no PopQA score was used to tune it. Grouping uses passage and augmentation hashes, without held-out benchmark questions or answers. Shared factor training across a fixed retrieved-document corpus is part of the proposed method and differs from independent document training.",
        "",
        "Per-question EM/F1 are the scores stored by the author's evaluator; this report aggregates them without introducing another text scorer. Raw generations and extracted answers are preserved for every pair in [case_comparison.json](case_comparison.json). Complete numerical results, input hashes, and protocol metadata are in [comparison.json](comparison.json).",
        "",
        "## Sources",
        "",
        f"- [P-RAG v1 paper]({PAPER_URL}).",
        f"- [Official repository]({OFFICIAL_URL}), [PopQA configuration]({OFFICIAL_URL}/blob/main/configs/popqa_qwen2.5-1.5b-instruct.sh), [training]({OFFICIAL_URL}/blob/main/src/encode.py), [inference]({OFFICIAL_URL}/blob/main/src/inference.py), and [scoring]({OFFICIAL_URL}/blob/main/src/utils.py).",
        "",
    ])
    return "\n".join(rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-predictions", type=Path, required=True)
    parser.add_argument("--poly-predictions", type=Path, required=True)
    parser.add_argument("--poly-metrics", type=Path, required=True)
    parser.add_argument("--poly-config", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", choices=("prag", "combine"), default="prag")
    parser.add_argument("--expected-questions", type=int, default=300)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--official-checkpoint-bytes", type=int)
    args = parser.parse_args(argv)
    if min(args.expected_questions, args.bootstrap_samples) < 1:
        parser.error("expected-questions and bootstrap-samples must be positive")
    if args.official_checkpoint_bytes is not None and args.official_checkpoint_bytes < 1:
        parser.error("official-checkpoint-bytes must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    official = _read_json(args.official_predictions)
    poly = _read_json(args.poly_predictions)
    metrics = _read_json(args.poly_metrics)
    comparison, cases = compare_predictions(
        official, poly, expected_questions=args.expected_questions,
        bootstrap_samples=args.bootstrap_samples, seed=args.seed,
    )
    _validate_poly_metrics(metrics, comparison, args.label)
    config_path = args.poly_config or args.poly_metrics.parent / "config.json"
    config = _read_json(config_path) if config_path.exists() else {}
    if not isinstance(config, dict):
        raise ValueError("Poly config must be an object")
    if config.get("rank", 2) != 2 or config.get("alpha", 32) != 32:
        raise ValueError("Baseline parameter formula requires rank=2 and alpha=32")
    baseline_parameters = BASELINE_PARAMETERS_PER_OCCURRENCE * 3 * comparison["n"]
    comparison.update({
        "inference_method": args.label,
        "paper_references": {
            "source": PAPER_URL,
            "table": "Table 1, Qwen2.5-1.5B-Instruct, PopQA",
            "prag_f1": PAPER_F1["prag"], "combine_f1": PAPER_F1["combine"],
            "comparison_scope": "Published reference; not locally paired predictions",
        },
        "storage": {
            "passage_occurrences": 3 * comparison["n"],
            "official_parameters_per_occurrence": BASELINE_PARAMETERS_PER_OCCURRENCE,
            "official_adaptation_parameters": baseline_parameters,
            "poly_adaptation_parameters": metrics["trainable_parameters"],
            "parameter_reduction_fraction": 1 - metrics["trainable_parameters"] / baseline_parameters,
            "poly_checkpoint_bytes": metrics["checkpoint_bytes"],
            "official_checkpoint_bytes": args.official_checkpoint_bytes,
            "bank_count": metrics["bank_count"],
        },
        "poly_protocol": config,
        "poly_metrics": metrics,
        "input_files": {
            label: {"path": str(path), "sha256": _file_hash(path)}
            for label, path in (
                ("official_predictions", args.official_predictions),
                ("poly_predictions", args.poly_predictions),
                ("poly_metrics", args.poly_metrics),
            )
        },
    })
    if config_path.exists():
        comparison["input_files"]["poly_config"] = {
            "path": str(config_path), "sha256": _file_hash(config_path)
        }
    report = _report_markdown(comparison)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.output_dir / "comparison.json", comparison)
    _write_json(args.output_dir / "case_comparison.json", cases)
    (args.output_dir / "README.md").write_text(report, encoding="utf-8")
    print(json.dumps({
        "n": comparison["n"], "official": comparison["official"],
        "poly": comparison["poly"],
        "f1_difference_pp": comparison["delta_poly_minus_official"]["f1"]["percentage_points"],
        "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
