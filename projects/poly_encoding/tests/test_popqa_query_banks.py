"""Query-triplet grouping, provenance, and temporary protocol integration."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from projects.poly_encoding import popqa_data, popqa_study
from projects.poly_encoding.popqa_data import DEFAULT_AUGMENT_MODEL
from projects.poly_encoding.popqa_query_banks import (
    QUERY_GROUPING,
    group_query_occurrences,
    query_bank_protocol,
    query_dataset_manifest,
)


def occurrences():
    """Interleaved retrievals whose global hash groups mix the two queries."""
    return [
        {
            "doc_id": f"q{query:04d}_p{pid}",
            "question_index": query,
            "pid": pid,
            "passage_sha256": digest,
            "content_sha256": digest,
            "passage": f"Passage {query}/{pid}",
            "rewrite": f"Rewrite {query}/{pid}",
            "qa": [{"question": "Generated?", "answer": "Fact"}],
        }
        for query, pid, digest in (
            (7, 0, "f"), (2, 1, "e"), (7, 2, "c"),
            (2, 2, "d"), (7, 1, "a"), (2, 0, "b"),
        )
    ]


def cached_fixture():
    rows = []
    for query in range(2):
        passages = [f"Article {query}/{pid}" for pid in range(3)]
        rows.append({
            "test_id": query,
            "question": f"Held-out question {query}?",
            "answer": [f"Held-out answer {query}"],
            "passages": passages,
            "augment": [{
                "pid": pid,
                "passage": passage,
                f"{DEFAULT_AUGMENT_MODEL}_rewrite": f"Rewrite {passage}",
                f"{DEFAULT_AUGMENT_MODEL}_qa": [{
                    "question": f"Generated question {pid}/{index}?",
                    "answer": f"Fact {index}",
                    "full_answer": f"The fact is {index}.",
                } for index in range(3)],
            } for pid, passage in enumerate(passages)],
        })
    return rows


class QueryBankGroupingTests(unittest.TestCase):
    def test_triplets_preserve_previous_relative_hash_order_without_cross_query_docs(self):
        source = occurrences()
        before = copy.deepcopy(source)
        groups = group_query_occurrences(source)
        self.assertEqual(
            [[row["doc_id"] for row in group] for group in groups],
            [
                ["q0002_p0", "q0002_p2", "q0002_p1"],
                ["q0007_p1", "q0007_p2", "q0007_p0"],
            ],
        )
        self.assertEqual(source, before)
        self.assertEqual(
            [[row["doc_id"] for row in group] for group in groups],
            [[row["doc_id"] for row in group]
             for group in group_query_occurrences(list(reversed(source)))],
        )
        legacy = popqa_data.group_occurrences(source, 3)
        self.assertNotEqual(
            [[row["doc_id"] for row in group] for group in groups],
            [[row["doc_id"] for row in group] for group in legacy],
        )

    def test_repeated_passages_remain_separate_occurrences(self):
        source = occurrences()
        for row in source:
            row["passage"] = "Identical text"
            row["passage_sha256"] = "same"
            row["content_sha256"] = "same"
        groups = group_query_occurrences(source)
        self.assertEqual([len(group) for group in groups], [3, 3])
        self.assertEqual(len({row["doc_id"] for group in groups for row in group}), 6)
        self.assertEqual(
            [[row["pid"] for row in group] for group in groups],
            [[0, 1, 2], [0, 1, 2]],
        )

    def test_incomplete_duplicate_or_wrong_size_inputs_are_rejected(self):
        source = occurrences()
        invalid = [[], source[:-1], [*source, source[0]]]
        duplicate_pid = copy.deepcopy(source)
        duplicate_pid[0]["pid"] = 1
        invalid.append(duplicate_pid)
        duplicate_id = copy.deepcopy(source)
        duplicate_id[0]["doc_id"] = duplicate_id[1]["doc_id"]
        invalid.append(duplicate_id)
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                group_query_occurrences(value)
        for size in (1, 2, 4, 10):
            with self.subTest(size=size), self.assertRaises(ValueError):
                group_query_occurrences(source, size)

    def test_manifest_tracks_triplet_membership_without_using_held_out_labels(self):
        data = cached_fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "total.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            first = query_dataset_manifest(path, data)
            self.assertEqual(first["grouping"], QUERY_GROUPING)
            self.assertEqual(first["group_size"], 3)
            self.assertEqual(first["group_count"], 2)
            self.assertEqual(first["document_occurrences"], 6)
            for index, ids in enumerate(first["group_memberships"]):
                self.assertEqual(set(ids), {f"q{index:04d}_p{pid}" for pid in range(3)})
            changed = copy.deepcopy(data)
            changed[0]["question"] = "A different benchmark question?"
            changed[0]["answer"] = ["A different benchmark label"]
            path.write_text(json.dumps(changed), encoding="utf-8")
            second = query_dataset_manifest(path, changed)
            self.assertNotEqual(first["dataset_sha256"], second["dataset_sha256"])
            self.assertEqual(first["training_content_sha256"], second["training_content_sha256"])
            self.assertEqual(first["grouping_sha256"], second["grouping_sha256"])
            self.assertFalse(second["benchmark_qa_in_grouping"])


class QueryBankProtocolTests(unittest.TestCase):
    def test_context_patches_lazy_import_sources_and_restores_after_exception(self):
        originals = (
            popqa_data.group_occurrences,
            popqa_data.dataset_manifest,
            popqa_study.protocol_config,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "total.json"
            path.write_text(json.dumps(cached_fixture()), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                with query_bank_protocol():
                    self.assertIs(popqa_data.group_occurrences, group_query_occurrences)
                    manifest = popqa_data.dataset_manifest(path)
                    self.assertEqual(manifest["grouping"], QUERY_GROUPING)
                    self.assertEqual(manifest["group_count"], 2)
                    raise RuntimeError("intentional")
        self.assertIs(popqa_data.group_occurrences, originals[0])
        self.assertIs(popqa_data.dataset_manifest, originals[1])
        self.assertIs(popqa_study.protocol_config, originals[2])

    def test_configuration_changes_only_grouping_and_records_new_source_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "total.json"
            path.write_text(json.dumps(cached_fixture()), encoding="utf-8")
            (root / "adapter_model.safetensors").write_bytes(b"initial weight placeholder")
            args = SimpleNamespace(
                model=root, sample=2, epochs=1, group_size=3,
                lr=0.0003, router_lr=0.03, seed=42, init_adapter=root,
            )
            modules = SimpleNamespace(source_sha256={"src/encode.py": "source hash"})
            manifest = {"questions": 2}
            with patch.object(popqa_study.importlib.metadata, "version", return_value="test-runtime"):
                before = popqa_study.protocol_config(args, modules, path, manifest)
                with query_bank_protocol():
                    after = popqa_study.protocol_config(args, modules, path, manifest)
            self.assertEqual(after["grouping"], QUERY_GROUPING)
            for key in before:
                if key not in ("grouping", "source_sha256"):
                    self.assertEqual(before[key], after[key], key)
            for name, digest in before["source_sha256"].items():
                self.assertEqual(after["source_sha256"][name], digest)
            source_root = Path(popqa_data.__file__).parent
            for name in ("popqa_query_banks.py", "popqa_evaluate.py"):
                expected = hashlib.sha256((source_root / name).read_bytes()).hexdigest()
                self.assertEqual(after["source_sha256"][name], expected)


if __name__ == "__main__":
    unittest.main()
