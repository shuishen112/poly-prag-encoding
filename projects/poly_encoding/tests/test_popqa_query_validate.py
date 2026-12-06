"""Independent checks for query triplets and unchanged training settings."""

import copy
import unittest

from projects.poly_encoding.popqa_query_validate import (
    previous_configuration_checks,
    query_triplet_checks,
)


def occurrences():
    return [
        {
            "doc_id": f"q{query:04d}_p{pid}",
            "question_index": query,
            "pid": pid,
            "passage_sha256": str(2 - pid),
            "content_sha256": str(pid),
        }
        for query in range(2)
        for pid in range(3)
    ]


def memberships():
    return [[f"q{query:04d}_p{pid}" for pid in (2, 1, 0)] for query in range(2)]


class QueryBankConfigurationChecks(unittest.TestCase):
    def test_only_grouping_and_extra_recorded_sources_may_change(self):
        previous = {
            "epochs": 1,
            "router_lr": 0.03,
            "group_size": 10,
            "grouping": "hash groups",
            "source_sha256": {"frozen.py": "same"},
        }
        current = {
            **previous,
            "group_size": 3,
            "grouping": "query groups",
            "source_sha256": {"frozen.py": "same", "query_wrapper.py": "new"},
        }
        checks = previous_configuration_checks(current, previous)
        self.assertTrue(all(item["passed"] for item in checks.values()))
        current["router_lr"] = 0.3
        checks = previous_configuration_checks(current, previous)
        self.assertFalse(checks["same_non_grouping_training_configuration"]["passed"])
        self.assertIn("router_lr", checks["same_non_grouping_training_configuration"]["differing_settings"])

    def test_added_or_missing_training_settings_are_not_silently_ignored(self):
        previous = {"seed": 42, "source_sha256": {"frozen.py": "same"}}
        for current in (
            {"source_sha256": {"frozen.py": "same"}},
            {**previous, "new_training_option": True},
        ):
            checks = previous_configuration_checks(current, previous)
            self.assertFalse(checks["same_non_grouping_training_configuration"]["passed"])

    def test_changed_or_removed_legacy_sources_fail(self):
        previous = {"source_sha256": {"frozen.py": "same"}}
        for sources in ({"frozen.py": "different"}, {}):
            checks = previous_configuration_checks({"source_sha256": sources}, previous)
            self.assertFalse(checks["previous_training_source_hashes_preserved"]["passed"])


class QueryTripletIdentityChecks(unittest.TestCase):
    def test_valid_triplets_preserve_previous_relative_hash_order(self):
        checks = query_triplet_checks(occurrences(), memberships())
        self.assertTrue(all(item["passed"] for item in checks.values()))

    def test_cross_query_mix_fails_even_with_complete_coverage(self):
        groups = memberships()
        groups[0][0], groups[1][0] = groups[1][0], groups[0][0]
        checks = query_triplet_checks(occurrences(), groups)
        self.assertFalse(checks["one_complete_bank_per_query"]["passed"])
        self.assertTrue(checks["every_document_occurrence_used_once"]["passed"])

    def test_duplicate_occurrences_or_missing_passage_positions_fail(self):
        groups = memberships()
        groups[0][0] = groups[0][1]
        checks = query_triplet_checks(occurrences(), groups)
        self.assertFalse(checks["every_document_occurrence_used_once"]["passed"])
        source = copy.deepcopy(occurrences())
        source[0]["pid"] = 1
        checks = query_triplet_checks(source, memberships())
        self.assertFalse(checks["one_complete_bank_per_query"]["passed"])

    def test_retrieval_position_sort_is_detected_as_changed_training_order(self):
        groups = [[f"q{query:04d}_p{pid}" for pid in (0, 1, 2)] for query in range(2)]
        checks = query_triplet_checks(occurrences(), groups)
        self.assertTrue(checks["one_complete_bank_per_query"]["passed"])
        self.assertFalse(checks["within_query_previous_hash_order_preserved"]["passed"])


if __name__ == "__main__":
    unittest.main()
