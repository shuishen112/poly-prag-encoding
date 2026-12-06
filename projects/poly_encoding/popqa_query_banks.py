"""Run common/residual Poly with one bank per cached query retrieval triple.

This changes bank membership while reusing the original PopQA training and
evaluation functions. Frozen files from the earlier hash-group experiment are
left unchanged so their checkpoints and provenance remain reproducible.
"""

from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys

from . import popqa_data, popqa_study


QUERY_GROUPING = (
    "one bank per query's three retrieved document occurrences; "
    "within-bank previous passage/content hash order"
)
_ORIGINAL_MANIFEST = popqa_data.dataset_manifest
_ORIGINAL_PROTOCOL = popqa_study.protocol_config


def group_query_occurrences(occurrences, group_size=3):
    """Keep every query's p0/p1/p2 together, preserving their old relative order."""
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size != 3:
        raise ValueError("Query-local banks require exactly --group-size 3")
    if not occurrences:
        raise ValueError("At least one query retrieval triple is required")
    grouped = defaultdict(list)
    seen = set()
    for document in occurrences:
        query_index, pid = document["question_index"], document["pid"]
        if (
            isinstance(query_index, bool) or not isinstance(query_index, int)
            or query_index < 0 or isinstance(pid, bool) or pid not in (0, 1, 2)
        ):
            raise ValueError("Expected a nonnegative query index and passage pid 0, 1, or 2")
        doc_id = document["doc_id"]
        if doc_id != f"q{query_index:04d}_p{pid}" or doc_id in seen:
            raise ValueError("Document occurrence IDs must be unique and match query/pid")
        seen.add(doc_id)
        grouped[query_index].append(document)
    banks = []
    for query_index in sorted(grouped):
        documents = grouped[query_index]
        if len(documents) != 3 or {item["pid"] for item in documents} != {0, 1, 2}:
            raise ValueError(f"Query {query_index} does not have exactly p0, p1, p2")
        banks.append(sorted(
            documents,
            key=lambda item: (
                item["passage_sha256"], item["content_sha256"], item["doc_id"]
            ),
        ))
    return banks


def query_dataset_manifest(
    path, data=None, *, augment_model=popqa_data.DEFAULT_AUGMENT_MODEL, group_size=3
):
    """Retain the original data audit and replace only group membership fields."""
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size != 3:
        raise ValueError("Query-local banks require group_size=3")
    data = popqa_data.load_popqa(path, augment_model=augment_model) if data is None else data
    result = _ORIGINAL_MANIFEST(
        path, data, augment_model=augment_model, group_size=group_size
    )
    groups = group_query_occurrences(
        popqa_data.document_occurrences(data, augment_model), group_size
    )
    memberships = [[item["doc_id"] for item in group] for group in groups]
    canonical = json.dumps(
        memberships, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    result.update(
        grouping=QUERY_GROUPING, group_size=3, group_count=len(groups),
        group_memberships=memberships,
        grouping_sha256=hashlib.sha256(canonical).hexdigest(),
        benchmark_qa_in_grouping=False,
        query_retrieval_membership_in_grouping=True,
    )
    return result


def _query_protocol(args, modules, data_path, manifest):
    if args.group_size != 3:
        raise ValueError("Query-local banks require exactly --group-size 3")
    config = _ORIGINAL_PROTOCOL(args, modules, data_path, manifest)
    config["grouping"] = QUERY_GROUPING
    for name in ("popqa_query_banks.py", "popqa_evaluate.py"):
        config["source_sha256"][name] = popqa_study.file_hash(Path(__file__).parent / name)
    return config


@contextmanager
def query_bank_protocol():
    """Temporarily select query-local grouping; restore functions on all exits."""
    originals = (
        popqa_data.group_occurrences,
        popqa_data.dataset_manifest,
        popqa_study.protocol_config,
    )
    popqa_data.group_occurrences = group_query_occurrences
    popqa_data.dataset_manifest = query_dataset_manifest
    popqa_study.protocol_config = _query_protocol
    try:
        yield
    finally:
        (
            popqa_data.group_occurrences,
            popqa_data.dataset_manifest,
            popqa_study.protocol_config,
        ) = originals


def main(argv=None):
    from .popqa_evaluate import positional_generate_compat

    argv = list(sys.argv[1:] if argv is None else argv)
    # An explicit conflicting flag is rejected by the group/protocol validators.
    with query_bank_protocol(), positional_generate_compat():
        popqa_study.main(["--group-size", "3", *argv])


if __name__ == "__main__":
    main()
