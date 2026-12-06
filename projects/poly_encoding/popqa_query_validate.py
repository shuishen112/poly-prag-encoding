"""Audit query-local three-document Poly banks against the frozen prior run.

The original validator still performs source, checkpoint, tokenizer, exposure,
and routing checks. This companion independently verifies query triplets and
that only grouping-related configuration changed from the ten-document run.
"""

import argparse
import json
from pathlib import Path


GROUPING_CONFIG_KEYS = {"group_size", "grouping", "source_sha256"}


def previous_configuration_checks(current, previous):
    """Keep every non-grouping setting and every old source hash identical."""
    current_settings = {
        key: value for key, value in current.items() if key not in GROUPING_CONFIG_KEYS
    }
    previous_settings = {
        key: value for key, value in previous.items() if key not in GROUPING_CONFIG_KEYS
    }
    differing_settings = {
        key: {
            "previous_present": key in previous_settings,
            "current_present": key in current_settings,
            "previous": previous_settings.get(key),
            "current": current_settings.get(key),
        }
        for key in sorted(set(current_settings) | set(previous_settings))
        if (
            key not in current_settings
            or key not in previous_settings
            or current_settings[key] != previous_settings[key]
        )
    }
    old_sources = previous.get("source_sha256", {})
    current_sources = current.get("source_sha256", {})
    source_checks = {
        name: name in current_sources and current_sources[name] == value
        for name, value in old_sources.items()
    }
    return {
        "same_non_grouping_training_configuration": {
            "passed": not differing_settings,
            "differing_settings": differing_settings,
            "excluded_grouping_fields": sorted(GROUPING_CONFIG_KEYS),
        },
        "previous_training_source_hashes_preserved": {
            "passed": bool(source_checks) and all(source_checks.values()),
            "files": source_checks,
            "additional_recorded_sources": sorted(set(current_sources) - set(old_sources)),
        },
    }


def query_triplet_checks(occurrences, memberships):
    """Verify bank identities/order independently of the training grouping helper."""
    by_query = {}
    occurrence_ids = []
    for document in occurrences:
        by_query.setdefault(document["question_index"], []).append(document)
        occurrence_ids.append(document["doc_id"])
    query_ids = sorted(by_query)
    expected = []
    invalid_queries = []
    for query_id in query_ids:
        documents = by_query[query_id]
        if len(documents) != 3 or {doc["pid"] for doc in documents} != {0, 1, 2}:
            invalid_queries.append(query_id)
        ordered = sorted(
            documents,
            key=lambda doc: (
                doc["passage_sha256"], doc["content_sha256"], doc["doc_id"]
            ),
        )
        expected.append([document["doc_id"] for document in ordered])
    flattened = [document_id for bank in memberships for document_id in bank]
    id_to_query = {
        document["doc_id"]: document["question_index"] for document in occurrences
    }
    mixed_banks = []
    for index, bank in enumerate(memberships):
        if (
            len(bank) != 3
            or any(document_id not in id_to_query for document_id in bank)
            or len({id_to_query.get(document_id) for document_id in bank}) != 1
        ):
            mixed_banks.append(index)
    return {
        "one_complete_bank_per_query": {
            "passed": (
                query_ids == list(range(len(query_ids)))
                and len(memberships) == len(query_ids)
                and not invalid_queries
                and not mixed_banks
            ),
            "queries": len(query_ids),
            "banks": len(memberships),
            "invalid_source_triplets": invalid_queries,
            "mixed_or_incomplete_banks": mixed_banks,
        },
        "every_document_occurrence_used_once": {
            "passed": (
                len(occurrence_ids) == len(set(occurrence_ids))
                and len(flattened) == len(set(flattened))
                and set(flattened) == set(occurrence_ids)
            ),
            "source_occurrences": len(occurrence_ids),
            "bank_occurrences": len(flattened),
        },
        "within_query_previous_hash_order_preserved": {
            "passed": memberships == expected,
            "order": "passage_sha256, content_sha256, doc_id; banks by query index",
        },
    }


def validate_query_run(
    official_root,
    official_offline_root,
    poly_run,
    init_adapter,
    previous_poly_run,
    *,
    official_provenance=None,
    include_router_diagnostics=True,
):
    from .popqa_data import document_occurrences, load_popqa
    from .popqa_query_banks import QUERY_GROUPING, query_bank_protocol
    from .popqa_validate import MODEL_ALIAS, file_hash, read_json, validate_popqa_run

    with query_bank_protocol():
        report = validate_popqa_run(
            official_root,
            official_offline_root,
            poly_run,
            init_adapter,
            official_provenance=official_provenance,
            include_router_diagnostics=include_router_diagnostics,
        )
    poly_run = Path(poly_run)
    previous_poly_run = Path(previous_poly_run)
    config = read_json(poly_run / "config.json")
    previous = read_json(previous_poly_run / "config.json")
    manifest = read_json(poly_run / "dataset_manifest.json")
    data_path = (
        Path(official_root) / "data_aug" / "popqa" / MODEL_ALIAS / "total.json"
    )
    data = load_popqa(data_path, sample=config["sample"])
    occurrences = document_occurrences(data)
    report["checks"].update(previous_configuration_checks(config, previous))
    report["checks"].update(
        query_triplet_checks(occurrences, manifest["group_memberships"])
    )
    report["checks"]["query_grouping_configuration"] = {
        "passed": config.get("group_size") == 3 and config.get("grouping") == QUERY_GROUPING,
        "group_size": config.get("group_size"),
        "grouping": config.get("grouping"),
    }
    prior_audit = previous_poly_run.parent / "alignment_audit.json"
    if prior_audit.exists():
        prior = read_json(prior_audit)
        keys = (
            "rows_per_epoch",
            "nonpadding_tokens_per_epoch",
            "causal_lm_target_tokens_per_epoch",
            "optimizer_steps_per_method",
            "nonpadding_tokens_seen_per_method",
            "ordered_occurrence_token_hashes_sha256",
        )
        same = {
            key: report["training_inputs"][key] == prior["training_inputs"][key]
            for key in keys
        }
        report["checks"]["previous_run_training_exposure_identical"] = {
            "passed": prior.get("passed") is True and all(same.values()),
            "fields": same,
            "previous_audit": str(prior_audit),
            "previous_audit_sha256": file_hash(prior_audit),
        }
    report["query_bank_comparison"] = {
        "previous_poly_run": str(previous_poly_run),
        "previous_config_sha256": file_hash(previous_poly_run / "config.json"),
        "previous_group_size": previous.get("group_size"),
        "current_group_size": 3,
        "latent_experts_per_bank": 2,
        "latent_experts_total": 2 * len(manifest["group_memberships"]),
        "routing": "Learned static document-occurrence ID routes; no query-text router",
        "scope": (
            "Banks are specific to the cached query retrieval triplets. This changes "
            "group membership and compression ratio, while the recorded non-grouping "
            "training configuration and legacy training implementation remain fixed."
        ),
    }
    report["passed"] = not report["errors"] and all(
        item["passed"] for item in report["checks"].values()
    )
    return report


def main(argv=None):
    from .popqa_validate import VerificationFailure

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--official-offline-root", type=Path, required=True)
    parser.add_argument("--poly-run", type=Path, required=True)
    parser.add_argument("--init-adapter", type=Path, required=True)
    parser.add_argument("--previous-poly-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--official-provenance", type=Path)
    parser.add_argument("--skip-router-diagnostics", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = validate_query_run(
            args.official_root,
            args.official_offline_root,
            args.poly_run,
            args.init_adapter,
            args.previous_poly_run,
            official_provenance=args.official_provenance,
            include_router_diagnostics=not args.skip_router_diagnostics,
        )
    except VerificationFailure as error:
        report = error.report
        if str(error) not in report["errors"]:
            report["errors"].append(str(error))
    except Exception as error:
        report = {
            "passed": False,
            "checks": {},
            "errors": [f"{type(error).__name__}: {error}"],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps({
        "passed": report["passed"],
        "failed_checks": [
            name for name, item in report["checks"].items() if not item["passed"]
        ],
        "errors": report["errors"],
        "report": str(args.output),
    }))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
