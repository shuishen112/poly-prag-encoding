"""Dependency-light data/provenance helpers for the official PopQA comparison.

The published augmentation is kept occurrence-by-occurrence, matching the
author's ``data_{question}/passage_{pid}`` adapter identities.  Benchmark
questions/answers never enter the training-content digest or grouping key.
Training serialization is deliberately delegated to the official
``encode.get_train_data``; no copy of that implementation lives here.
"""

import builtins
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
import uuid


DEFAULT_AUGMENT_MODEL = "qwen2.5-1.5b-instruct"


def _canonical_bytes(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _string(value, location, *, allow_empty=False):
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        qualifier = "a string" if allow_empty else "a nonempty string"
        raise ValueError(f"{location} must be {qualifier}")


def _positive_integer(value, location):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{location} must be a positive integer")


def _validate_popqa(data, augment_model):
    if not isinstance(data, list) or not data:
        raise ValueError("PopQA data must be a nonempty JSON list")
    rewrite_key = f"{augment_model}_rewrite"
    qa_key = f"{augment_model}_qa"
    seen_test_ids = set()
    for index, item in enumerate(data):
        location = f"question[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{location} must be an object")
        test_id = item.get("test_id")
        if (
            isinstance(test_id, bool)
            or not isinstance(test_id, int)
            or test_id < 0
            or test_id in seen_test_ids
        ):
            raise ValueError(f"{location}.test_id must be a unique nonnegative integer")
        seen_test_ids.add(test_id)
        _string(item.get("question"), f"{location}.question")
        answers = item.get("answer")
        if isinstance(answers, str):
            _string(answers, f"{location}.answer")
        elif isinstance(answers, list) and answers:
            for answer in answers:
                _string(answer, f"{location}.answer")
        else:
            raise ValueError(f"{location}.answer must be a string or nonempty list")
        passages, augments = item.get("passages"), item.get("augment")
        if not isinstance(passages, list) or len(passages) != 3:
            raise ValueError(f"{location}.passages must contain three retrieved passages")
        if not isinstance(augments, list) or len(augments) != len(passages):
            raise ValueError(f"{location}.augment must match the three passages")
        for pid, (passage, augment) in enumerate(zip(passages, augments)):
            where = f"{location}.augment[{pid}]"
            _string(passage, f"{location}.passages[{pid}]")
            if not isinstance(augment, dict):
                raise ValueError(f"{where} must be an object")
            if augment.get("pid") != pid:
                raise ValueError(f"{where}.pid must equal its passage position")
            if augment.get("passage") != passage:
                raise ValueError(f"{where}.passage differs from retrieved passage")
            _string(augment.get(rewrite_key), f"{where}.{rewrite_key}")
            qas = augment.get(qa_key)
            if not isinstance(qas, list) or len(qas) != 3:
                raise ValueError(f"{where}.{qa_key} must contain three training QA pairs")
            for qid, qa in enumerate(qas):
                if not isinstance(qa, dict):
                    raise ValueError(f"{where}.{qa_key}[{qid}] must be an object")
                _string(qa.get("question"), f"{where}.{qa_key}[{qid}].question")
                # Published augmentations contain a few empty generated answers.
                # Retain them exactly instead of silently changing author data.
                for key in ("answer", "full_answer"):
                    _string(
                        qa.get(key), f"{where}.{qa_key}[{qid}].{key}", allow_empty=True
                    )


def load_popqa(
    path, *, sample=None, expected_questions=None, augment_model=DEFAULT_AUGMENT_MODEL
):
    """Load/validate official PopQA JSON, optionally select its first N questions.

    No count of 300 is hardcoded.  Use ``expected_questions=300`` when auditing
    the full published file, or ``sample=N`` for an explicitly labeled smoke run.
    Validation preserves the cached retrieval order and every augmentation.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    _validate_popqa(data, augment_model)
    if sample is not None:
        _positive_integer(sample, "sample")
        if sample > len(data):
            raise ValueError(f"Requested {sample} questions, but file contains {len(data)}")
        data = data[:sample]
    if expected_questions is not None:
        _positive_integer(expected_questions, "expected_questions")
        if len(data) != expected_questions:
            raise ValueError(
                f"Expected {expected_questions} selected questions, found {len(data)}"
            )
    return data


def document_occurrences(data, augment_model=DEFAULT_AUGMENT_MODEL):
    """Flatten retrieved occurrences without conflating repeated passage text.

    ``qa`` contains only document-generated training QA.  The held-out benchmark
    question/answer is intentionally absent.  Content hashes cover the complete
    rewrite and generated-QA objects, including ``full_answer`` and extra fields.
    """
    _validate_popqa(data, augment_model)
    occurrences = []
    for question_index, item in enumerate(data):
        for pid, augment in enumerate(item["augment"]):
            content = {
                "passage": augment["passage"],
                "rewrite": augment[f"{augment_model}_rewrite"],
                "qa": copy.deepcopy(augment[f"{augment_model}_qa"]),
            }
            occurrences.append(
                {
                    "doc_id": f"q{question_index:04d}_p{pid}",
                    "question_index": question_index,
                    "pid": pid,
                    **content,
                    "passage_sha256": hashlib.sha256(
                        content["passage"].encode("utf-8")
                    ).hexdigest(),
                    "content_sha256": _digest(content),
                }
            )
    return occurrences


def group_occurrences(occurrences, group_size=10):
    """Sort by passage/content hashes and stable IDs, then make fixed-size banks.

    Group membership uses no benchmark questions, answers, evaluation
    predictions, or scores.  Stable occurrence IDs only break exact content
    ties.  A final smaller bank is retained.
    """
    _positive_integer(group_size, "group_size")
    if not occurrences:
        raise ValueError("At least one document occurrence is required")
    ids = [item["doc_id"] for item in occurrences]
    if len(set(ids)) != len(ids):
        raise ValueError("Document occurrence IDs must be unique")
    ordered = sorted(
        occurrences,
        key=lambda item: (
            item["passage_sha256"], item["content_sha256"], item["doc_id"]
        ),
    )
    return [ordered[start : start + group_size] for start in range(0, len(ordered), group_size)]


def dataset_manifest(
    path, data=None, *, augment_model=DEFAULT_AUGMENT_MODEL, group_size=10
):
    """Describe the source file, selected data, training content, and fixed banks."""
    path = Path(path)
    data = load_popqa(path, augment_model=augment_model) if data is None else data
    occurrences = document_occurrences(data, augment_model)
    groups = group_occurrences(occurrences, group_size)
    memberships = [[item["doc_id"] for item in group] for group in groups]
    return {
        "source_file": str(path),
        "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "selected_data_sha256": _digest(data),
        "augment_model": augment_model,
        "question_count": len(data),
        "document_occurrences": len(occurrences),
        "unique_passages": len({item["passage_sha256"] for item in occurrences}),
        "unique_augmentations": len({item["content_sha256"] for item in occurrences}),
        "training_qa_count": sum(len(item["qa"]) for item in occurrences),
        "empty_generated_answers": sum(
            qa["answer"] == "" for item in occurrences for qa in item["qa"]
        ),
        "empty_generated_full_answers": sum(
            qa["full_answer"] == "" for item in occurrences for qa in item["qa"]
        ),
        "training_content_sha256": _digest(
            [item["content_sha256"] for item in occurrences]
        ),
        "grouping": "sort(passage_sha256,content_sha256,doc_id), consecutive chunks",
        "benchmark_qa_in_grouping": False,
        "group_size": group_size,
        "group_count": len(groups),
        "group_memberships": memberships,
        "grouping_sha256": _digest(memberships),
    }


def load_official_modules(official_root):
    """Import author modules privately while preserving their bare sibling imports.

    Heavy dependencies are imported only when this helper is called.  The
    module-local import hook also handles ``encode.get_train_data``'s lazy
    ``from prompt_template import get_prompt`` without installing a global
    ``utils`` or ``prompt_template`` alias or changing ``sys.path``.

    The caller receives ``root_dir_path``, ``prompt_template``, ``utils``,
    ``encode``, ``inference``, and a ``source_sha256`` mapping.  Official prompt,
    row construction, and scoring functions can be called directly.
    """
    root = Path(official_root).resolve()
    source = root / "src"
    names = ("root_dir_path", "prompt_template", "utils", "encode", "inference")
    files = {name: source / f"{name}.py" for name in names}
    for name, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing official {name} module: {path}")
    namespace = f"_poly_prag_official_{uuid.uuid4().hex}"
    package = types.ModuleType(namespace)
    package.__path__ = [str(source)]
    sys.modules[namespace] = package
    registry = {}

    def official_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in names:
            if name not in registry:
                raise ImportError(f"Official sibling {name} has not been loaded yet")
            return registry[name]
        return builtins.__import__(name, globals, locals, fromlist, level)

    module_builtins = {**vars(builtins), "__import__": official_import}
    try:
        for name, path in files.items():
            qualified = f"{namespace}.{name}"
            spec = importlib.util.spec_from_file_location(qualified, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot import official module: {path}")
            module = importlib.util.module_from_spec(spec)
            module.__dict__["__builtins__"] = module_builtins
            registry[name] = module
            sys.modules[qualified] = module
            setattr(package, name, module)
            spec.loader.exec_module(module)
            if name == "root_dir_path":
                module.ROOT_DIR = str(root)
    except BaseException:
        for name in tuple(sys.modules):
            if name == namespace or name.startswith(namespace + "."):
                del sys.modules[name]
        raise
    return types.SimpleNamespace(
        official_root=root,
        **registry,
        source_sha256={
            f"src/{name}.py": hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in files.items()
        },
    )
