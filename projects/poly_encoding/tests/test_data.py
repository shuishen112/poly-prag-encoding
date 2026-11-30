"""Standard-library checks for case data, held-out questions, and QA metrics."""

import copy
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from projects.poly_encoding.data import (
    load_case_data,
    normalize_answer,
    qa_prompt,
    score_answer,
    summarize_predictions,
    training_rows,
)


FIXTURE = Path(__file__).resolve().parents[1] / "data" / "ten_documents.json"


class CaseDataTests(unittest.TestCase):
    def setUp(self):
        self.data = load_case_data(FIXTURE)
        self.documents = self.data["documents"]

    def test_fixture_has_ten_documents_and_forty_held_out_questions(self):
        self.assertEqual(len(self.documents), 10)
        self.assertEqual(len({doc["id"] for doc in self.documents}), 10)
        counts = Counter(
            question["kind"]
            for doc in self.documents
            for question in doc["eval_qa"]
        )
        self.assertEqual(counts, {"paraphrase": 30, "interference": 10})
        for doc in self.documents:
            self.assertEqual(len(doc["train_qa"]), 3)
            for qa in doc["train_qa"]:
                self.assertIn(qa["answer"].lower(), doc["text"].lower())
            for qa in doc["eval_qa"]:
                self.assertTrue(
                    any(answer.lower() in doc["text"].lower() for answer in qa["answers"])
                )

    def test_training_exposure_is_balanced_and_eval_questions_do_not_leak(self):
        rows = training_rows(self.documents)
        self.assertEqual(len(rows), 40)
        self.assertEqual(set(Counter(row["doc_id"] for row in rows).values()), {4})
        self.assertEqual(Counter(row["kind"] for row in rows), {"qa": 30, "rewrite": 10})
        all_train_text = "\n".join(row["text"] for row in rows).casefold()
        for doc in self.documents:
            own_rows = [row for row in rows if row["doc_id"] == doc["id"]]
            self.assertEqual(len(own_rows), 4)
            for row in own_rows:
                if row["kind"] == "qa":
                    self.assertIn(doc["text"], row["text"])
            self.assertTrue(any(doc["rewrite"] in row["text"] for row in own_rows))
            for qa in doc["eval_qa"]:
                self.assertNotIn(qa["question"].casefold(), all_train_text)
                prompt = qa_prompt(qa["question"])
                self.assertIn(qa["question"], prompt)
                self.assertNotIn(doc["text"], prompt)
                context_prompt = qa_prompt(qa["question"], context=doc["text"])
                self.assertIn(doc["text"], context_prompt)

    def assert_invalid(self, modified):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "bad_case.json"
            target.write_text(json.dumps(modified), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_case_data(target)

    def test_duplicate_document_ids_are_rejected(self):
        modified = copy.deepcopy(self.data)
        modified["documents"][1]["id"] = modified["documents"][0]["id"]
        self.assert_invalid(modified)

    def test_empty_answer_references_are_rejected(self):
        modified = copy.deepcopy(self.data)
        modified["documents"][0]["eval_qa"][0]["answers"] = []
        self.assert_invalid(modified)

    def test_train_eval_question_overlap_is_rejected(self):
        modified = copy.deepcopy(self.data)
        doc = modified["documents"][0]
        doc["eval_qa"][0]["question"] = doc["train_qa"][0]["question"]
        self.assert_invalid(modified)

    def test_question_copied_from_another_documents_training_is_rejected(self):
        modified = copy.deepcopy(self.data)
        training_question = modified["documents"][1]["train_qa"][0]["question"]
        modified["documents"][0]["eval_qa"][0]["question"] = (
            training_question.upper() + "!"
        )
        self.assert_invalid(modified)


class QAMetricTests(unittest.TestCase):
    def test_normalization_and_best_reference_alias(self):
        self.assertEqual(normalize_answer(" The AMBER, signal! "), "amber signal")
        metrics = score_answer("the cedar quay", ["Cedar Bay", "Cedar Quay"])
        self.assertEqual(metrics, {"em": 1.0, "f1": 1.0})

    def test_f1_uses_multiset_token_overlap_and_partial_credit(self):
        partial = score_answer("Cedar", ["Cedar Bay"])
        self.assertEqual(partial["em"], 0.0)
        self.assertAlmostEqual(partial["f1"], 2 / 3)
        repeated = score_answer("red red blue", ["red blue blue"])
        self.assertAlmostEqual(repeated["f1"], 2 / 3)
        self.assertEqual(score_answer("", ["Cedar Bay"]), {"em": 0.0, "f1": 0.0})

    def test_summary_weights_questions_and_separates_interference(self):
        rows = [
            {"doc_id": "a", "kind": "paraphrase", "em": 1.0, "f1": 1.0},
            {"doc_id": "a", "kind": "paraphrase", "em": 1.0, "f1": 1.0},
            {"doc_id": "b", "kind": "interference", "em": 0.0, "f1": 0.0},
        ]
        summary = summarize_predictions(rows)
        self.assertEqual(summary["overall"]["n"], 3)
        self.assertAlmostEqual(summary["overall"]["f1"], 2 / 3)
        self.assertEqual(summary["by_document"]["a"]["em"], 1.0)
        self.assertEqual(summary["by_document"]["b"]["em"], 0.0)
        self.assertEqual(summary["by_kind"]["paraphrase"]["n"], 2)
        self.assertEqual(summary["by_kind"]["interference"]["f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
