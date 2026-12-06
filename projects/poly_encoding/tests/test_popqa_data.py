"""Standard-library checks for cached author data and isolated official imports."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

from projects.poly_encoding.popqa_data import (
    DEFAULT_AUGMENT_MODEL,
    dataset_manifest,
    document_occurrences,
    group_occurrences,
    load_official_modules,
    load_popqa,
)


def fixture():
    questions = []
    for index in range(2):
        passages = [f"Article {index}-{pid}" for pid in range(3)]
        questions.append(
            {
                "test_id": index,
                "question": f"Held-out benchmark question {index}?",
                "answer": [f"Gold {index}"],
                "passages": passages,
                "augment": [
                    {
                        "pid": pid,
                        "passage": passage,
                        f"{DEFAULT_AUGMENT_MODEL}_rewrite": f"Rewrite {passage}",
                        f"{DEFAULT_AUGMENT_MODEL}_qa": [
                            {
                                "question": f"Training question {pid}-{qid}?",
                                "answer": "" if qid == 2 else f"Fact {qid}",
                                "full_answer": f"The fact is {qid}.",
                            }
                            for qid in range(3)
                        ],
                    }
                    for pid, passage in enumerate(passages)
                ],
            }
        )
    return questions


class PopQADataTests(unittest.TestCase):
    def test_load_preserves_empty_generated_answer_and_optional_sample(self):
        original = fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "total.json"
            path.write_text(json.dumps(original), encoding="utf-8")
            self.assertEqual(load_popqa(path, expected_questions=2), original)
            self.assertEqual(load_popqa(path, sample=1), original[:1])
            with self.assertRaisesRegex(ValueError, "Expected 300"):
                load_popqa(path, expected_questions=300)
            with self.assertRaisesRegex(ValueError, "contains 2"):
                load_popqa(path, sample=3)

    def test_mismatched_cached_passage_is_rejected(self):
        data = fixture()
        data[0]["augment"][0]["passage"] = "A different article"
        with self.assertRaisesRegex(ValueError, "differs from retrieved passage"):
            document_occurrences(data)

    def test_duplicate_text_occurrences_and_distinct_augments_are_retained(self):
        data = fixture()
        data[1]["passages"][0] = data[0]["passages"][0]
        data[1]["augment"][0]["passage"] = data[0]["passages"][0]
        occurrences = document_occurrences(data)
        self.assertEqual(len(occurrences), 6)
        self.assertEqual([occurrences[0]["doc_id"], occurrences[3]["doc_id"]], ["q0000_p0", "q0001_p0"])
        self.assertEqual(occurrences[0]["passage_sha256"], occurrences[3]["passage_sha256"])
        self.assertNotEqual(occurrences[0]["content_sha256"], occurrences[3]["content_sha256"])
        self.assertNotIn("question", occurrences[0])
        self.assertNotIn("answer", occurrences[0])

    def test_grouping_ignores_held_out_qa_and_is_input_order_independent(self):
        data = fixture()
        occurrences = document_occurrences(data)
        original = [[item["doc_id"] for item in group] for group in group_occurrences(occurrences, 4)]
        data[0]["question"] = "A changed held-out query?"
        data[0]["answer"] = ["A changed label"]
        modified = document_occurrences(data)
        self.assertEqual(occurrences, modified)
        reversed_groups = group_occurrences(list(reversed(modified)), 4)
        self.assertEqual(original, [[item["doc_id"] for item in group] for group in reversed_groups])
        self.assertEqual([len(group) for group in reversed_groups], [4, 2])
        with self.assertRaisesRegex(ValueError, "positive integer"):
            group_occurrences(occurrences, 0)

    def test_manifest_separates_source_hash_from_training_group_hash(self):
        data = fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "total.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            first = dataset_manifest(path, group_size=4)
            self.assertEqual(first["question_count"], 2)
            self.assertEqual(first["document_occurrences"], 6)
            self.assertEqual(first["unique_passages"], 6)
            self.assertEqual(first["training_qa_count"], 18)
            self.assertEqual(first["empty_generated_answers"], 6)
            self.assertEqual(first["group_count"], 2)
            altered = copy.deepcopy(data)
            altered[0]["answer"] = ["Changed evaluation label"]
            path.write_text(json.dumps(altered), encoding="utf-8")
            second = dataset_manifest(path, group_size=4)
            self.assertNotEqual(first["dataset_sha256"], second["dataset_sha256"])
            self.assertNotEqual(first["selected_data_sha256"], second["selected_data_sha256"])
            self.assertEqual(first["training_content_sha256"], second["training_content_sha256"])
            self.assertEqual(first["grouping_sha256"], second["grouping_sha256"])


class OfficialImportTests(unittest.TestCase):
    def test_official_lazy_imports_use_private_siblings_and_preserve_globals(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "src"
            source.mkdir()
            sources = {
                "root_dir_path": "ROOT_DIR = '/wrong/default'\n",
                "prompt_template": "from root_dir_path import ROOT_DIR\ndef get_prompt(): return ROOT_DIR\n",
                "utils": "from prompt_template import get_prompt\ndef evaluate(): return get_prompt()\n",
                "encode": "import utils\ndef get_train_data():\n    from prompt_template import get_prompt\n    return get_prompt(), utils.evaluate()\n",
                "inference": "import prompt_template\nfrom utils import evaluate\ndef predict(): return evaluate(), prompt_template.get_prompt()\n",
            }
            for name, content in sources.items():
                (source / f"{name}.py").write_text(content, encoding="utf-8")
            before_path = list(sys.path)
            sentinels = {name: types.ModuleType(name) for name in sources}
            old = {name: sys.modules.get(name) for name in sources}
            try:
                sys.modules.update(sentinels)
                official = load_official_modules(root)
                self.assertEqual(official.root_dir_path.ROOT_DIR, str(root))
                self.assertEqual(official.encode.get_train_data(), (str(root), str(root)))
                self.assertEqual(official.inference.predict(), (str(root), str(root)))
                self.assertEqual(len(official.source_sha256), 5)
                self.assertEqual(sys.path, before_path)
                for name, sentinel in sentinels.items():
                    self.assertIs(sys.modules[name], sentinel)
            finally:
                for name, module in old.items():
                    if module is None:
                        sys.modules.pop(name, None)
                    else:
                        sys.modules[name] = module

    def test_failed_private_imports_are_cleaned_up(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "src"
            source.mkdir()
            for name in ("root_dir_path", "prompt_template", "utils", "encode", "inference"):
                (source / f"{name}.py").write_text(
                    "raise RuntimeError('broken author module')\n" if name == "utils" else "", encoding="utf-8"
                )
            before = {name for name in sys.modules if name.startswith("_poly_prag_official_")}
            with self.assertRaisesRegex(RuntimeError, "broken author module"):
                load_official_modules(directory)
            after = {name for name in sys.modules if name.startswith("_poly_prag_official_")}
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
