"""Focused checks for paired question alignment and report uncertainty."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from projects.poly_encoding.popqa_compare import compare_predictions, main


def predictions(scores):
    return [
        {
            "test_id": index, "question": f"Question {index}?",
            "answer": [f"Gold {index}", f"Alias {index}"],
            "text": f"Raw output {index}", "eval_predict": f"Output {index}",
            "em": str(em), "f1": str(f1),
        }
        for index, (em, f1) in enumerate(scores)
    ]


class PopQAComparisonTests(unittest.TestCase):
    def test_exact_identical_predictions_have_zero_difference_and_interval(self):
        baseline = predictions([(1, 1), (0, 0.5), (0, 0)])
        summary, cases = compare_predictions(
            baseline, copy.deepcopy(baseline), expected_questions=3,
            bootstrap_samples=100, seed=42,
        )
        self.assertEqual(summary["official"]["em"], 1 / 3)
        self.assertEqual(summary["official"]["f1"], 0.5)
        for metric in ("em", "f1"):
            self.assertEqual(summary["delta_poly_minus_official"][metric]["mean"], 0)
            self.assertEqual(summary["delta_poly_minus_official"][metric]["paired_bootstrap_95_ci"], [0, 0])
        self.assertEqual(summary["exact_match_disagreements"]["exact_mcnemar_two_sided_p"], 1)
        self.assertEqual(cases[0]["official"]["text"], "Raw output 0")

    def test_positive_mean_with_uncertain_interval_does_not_claim_clear_improvement(self):
        baseline = predictions([(0, 0)] * 4)
        poly = predictions([(1, 1), (0, 0), (0, 0), (0, 0)])
        summary, _ = compare_predictions(
            baseline, poly, expected_questions=4, bootstrap_samples=1000, seed=42,
        )
        delta = summary["delta_poly_minus_official"]["f1"]
        self.assertEqual(delta["mean"], 0.25)
        self.assertEqual(delta["paired_bootstrap_95_ci"][0], 0)
        self.assertIn("higher observed", delta["interpretation"])
        self.assertIn("includes zero", delta["interpretation"])
        repeat, _ = compare_predictions(
            baseline, poly, expected_questions=4, bootstrap_samples=1000, seed=42,
        )
        self.assertEqual(summary, repeat)

    def test_uniform_positive_difference_and_exact_mcnemar(self):
        baseline, poly = predictions([(0, 0)] * 4), predictions([(1, 1)] * 4)
        summary, cases = compare_predictions(
            baseline, poly, expected_questions=4, bootstrap_samples=20,
        )
        self.assertEqual(summary["delta_poly_minus_official"]["f1"]["paired_bootstrap_95_ci"], [1, 1])
        self.assertEqual(summary["exact_match_disagreements"]["exact_mcnemar_two_sided_p"], 0.125)
        self.assertTrue(all(case["exact_match_outcome"] == "poly_only_correct" for case in cases))

    def test_negative_difference_is_reported_as_lower(self):
        baseline, poly = predictions([(1, 1)] * 3), predictions([(0, 0)] * 3)
        summary, _ = compare_predictions(
            baseline, poly, expected_questions=3, bootstrap_samples=20,
        )
        delta = summary["delta_poly_minus_official"]["f1"]
        self.assertEqual(delta["mean"], -1)
        self.assertEqual(delta["paired_bootstrap_95_ci"], [-1, -1])
        self.assertIn("lower observed", delta["interpretation"])
        self.assertIn("entirely negative", delta["interpretation"])

    def test_question_alias_order_and_index_mismatch_are_rejected(self):
        baseline = predictions([(0, 0), (0, 0)])
        for key, value in (("question", "Different?"), ("answer", ["Alias 0", "Gold 0"]), ("test_id", 7)):
            changed = copy.deepcopy(baseline)
            changed[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare_predictions(baseline, changed, expected_questions=2, bootstrap_samples=2)
        with self.assertRaisesRegex(ValueError, "exactly 300"):
            compare_predictions(baseline, baseline, bootstrap_samples=2)

    def test_invalid_scores_are_rejected(self):
        baseline = predictions([(0, 0)])
        for key, value in (("f1", "NaN"), ("em", "0.5"), ("f1", 1.01), ("em", True)):
            changed = copy.deepcopy(baseline)
            changed[0][key] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                compare_predictions(baseline, changed, expected_questions=1, bootstrap_samples=2)

    def test_cli_writes_all_cases_and_checks_poly_aggregate(self):
        baseline = predictions([(0, 0), (1, 1)])
        poly = predictions([(1, 1), (1, 1)])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            official_path, poly_path = root / "official.json", root / "poly.json"
            metrics_path = root / "prag_metrics.json"
            official_path.write_text(json.dumps(baseline), encoding="utf-8")
            poly_path.write_text(json.dumps(poly), encoding="utf-8")
            metrics = {
                "n": 2, "method": "prag", "em": 1, "f1": 1,
                "bank_count": 1, "trainable_parameters": 3_528_504,
                "checkpoint_bytes": 14_248_759,
            }
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
            (root / "config.json").write_text(json.dumps({
                "epochs": 1, "rank": 2, "alpha": 32, "dtype": "float32",
                "group_size": 10, "router_lr": 0.03, "lr": 0.0003,
            }), encoding="utf-8")
            arguments = [
                "--official-predictions", str(official_path),
                "--poly-predictions", str(poly_path),
                "--poly-metrics", str(metrics_path),
                "--expected-questions", "2", "--bootstrap-samples", "30",
                "--output-dir", str(root / "report"),
            ]
            main(arguments)
            result = json.loads((root / "report/comparison.json").read_text())
            self.assertEqual(result["storage"]["official_adaptation_parameters"], 1_763_328 * 6)
            self.assertEqual(len(json.loads((root / "report/case_comparison.json").read_text())), 2)
            readme = (root / "report/README.md").read_text()
            self.assertIn("reduced 2-question engineering run", readme)
            self.assertIn("18.85", readme)
            self.assertIn("includes zero", readme)
            metrics["f1"] = 0.5
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "aggregate f1 disagrees"):
                main(arguments[:-1] + [str(root / "bad_report")])


if __name__ == "__main__":
    unittest.main()
