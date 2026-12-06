"""Inference-only, per-bank common-once control for frozen hash10 Poly banks."""

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import time

import torch

from .popqa_common_once import _sha, _write, common_once_merge, replay_comparison


def checkpoint_inventory(run):
    config = json.loads((run / "config.json").read_text())
    manifest = json.loads((run / "dataset_manifest.json").read_text())
    paths = sorted((run / "banks").glob("bank_*/adapter.pt"))
    groups = manifest["group_memberships"]
    if config["group_size"] != 10 or config["questions"] != 300:
        raise ValueError("Expected the complete frozen 300-question hash10 run")
    if len(paths) != 90 or len(groups) != 90 or any(len(group) != 10 for group in groups):
        raise ValueError("Expected all 90 ten-document checkpoints")
    if len({doc for group in groups for doc in group}) != 900:
        raise ValueError("Expected 900 distinct document occurrences")
    files = paths + [run / name for name in ("config.json", "dataset_manifest.json", "training.jsonl")]
    return {str(path.relative_to(run)): {"bytes": path.stat().st_size, "sha256": _sha(path)} for path in files}


def retrieval_invariance(run, output):
    """Require exact old outputs whenever every bank contributes one document."""
    manifest = json.loads((run / "dataset_manifest.json").read_text())
    expected = {doc: f"bank_{i:03d}" for i, group in enumerate(manifest["group_memberships"]) for doc in group}
    result = {"passed": True, "rule": "Pure common update is retained once per distinct bank, not once globally", "methods": {}}
    for mode in ("prag", "combine"):
        old = json.loads((run / f"{mode}_predictions.json").read_text())
        new = json.loads((output / f"{mode}_predictions.json").read_text())
        if len(old) != 300 or len(new) != 300:
            raise ValueError("Both original and control predictions must cover 300 questions")
        patterns, eligible, changed, violations = Counter(), [], [], []
        for i, (a, b) in enumerate(zip(old, new)):
            if any(a[key] != b[key] for key in ("test_id", "question", "answer", "retrieval")):
                raise ValueError(f"Question/retrieval mismatch at {mode}/{i}")
            if any(expected[doc] != bank for bank, doc in a["retrieval"]):
                raise ValueError(f"Retrieval differs from original hash grouping at {i}")
            counts = Counter(bank for bank, _ in a["retrieval"])
            pattern = "+".join(map(str, sorted(counts.values(), reverse=True)))
            patterns[pattern] += 1
            repeated = max(counts.values()) > 1
            if repeated:
                eligible.append(i)
            if a != b:
                changed.append(i)
                if not repeated:
                    violations.append(i)
        result["methods"][mode] = {
            "multiplicity_counts": dict(patterns), "eligible_to_change_test_ids": eligible,
            "changed_test_ids": changed, "distinct_bank_invariance_violations": violations,
            "unchanged_distinct_bank_questions": patterns.get("1+1+1", 0) - len(violations),
        }
        result["passed"] &= not violations
    return result


def main(argv=None):
    from . import popqa_evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--init-adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    run, output = args.run.resolve(), args.output_dir.resolve()
    if run == output or run in output.parents:
        raise ValueError("Keep control output outside the original training run")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output directory must be new or empty")
    config = json.loads((run / "config.json").read_text())
    for name, expected in config["source_sha256"].items():
        if _sha(Path(__file__).parent / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    started = time.monotonic()
    before = checkpoint_inventory(run)
    output.mkdir(parents=True, exist_ok=True)
    _write(output / "checkpoint_inventory_before.json", before)
    _write(output / "ablation.json", {
        "training_run": str(run), "training_config_sha256": _sha(run / "config.json"),
        "checkpoint_count": 90, "training_steps_added": 0,
        "scope": "Inference only; identical trained hash10 factors, document routes and grouping",
        "original_update_per_bank": "k_b Ac_b Bc_b + sum_b(q)(Ac_b Db_b+Da_b Bc_b) + sum_b(q^2)Da_b Db_b",
        "common_once_update_per_bank": "Ac_b Bc_b + sum_b(q)(Ac_b Db_b+Da_b Bc_b) + sum_b(q^2)Da_b Db_b",
        "changed_coefficient": "Pure common count k_b -> 1 independently within each retrieved bank",
        "unchanged": ["training", "backbone", "factor tensors", "router tensors", "bank grouping", "retrieval", "prompts", "scoring", "greedy decoding", "alpha/rank scaling", "cross terms", "residual-squared term"],
        "new_source_sha256": {name: _sha(Path(__file__).parent / name) for name in ("popqa_hash10_common_once.py", "popqa_common_once.py", "popqa_evaluate.py")},
        "configuration_note": "Per-variant config.json remains the frozen training configuration; changed inference semantics are recorded here",
    })

    def evaluate_variant(name, methods, once):
        directory = output / name
        directory.mkdir()
        (directory / "banks").symlink_to(run / "banks", target_is_directory=True)
        forwarded = [
            "--official-root", str(args.official_root.resolve()),
            "--model", config["model"], "--init-adapter", str(args.init_adapter.resolve()),
            "--output-dir", str(directory), "--group-size", "10",
            "--sample", str(config["sample"]), "--epochs", str(config["epochs"]),
            "--lr", str(config["lr"]), "--router-lr", str(config["router_lr"]),
            "--seed", str(config["seed"]), "--inference-methods", *methods,
        ]
        if once:
            with common_once_merge():
                popqa_evaluate.main(forwarded)
        else:
            popqa_evaluate.main(forwarded)
        if json.loads((directory / "config.json").read_text()) != config:
            raise ValueError(f"Non-merge configuration changed for {name}")
        gc.collect()
        torch.cuda.empty_cache()
        return directory

    replay = evaluate_variant("original_sum_replay", ["prag"], False)
    replay_check = replay_comparison(run, replay)
    print(json.dumps({"event": "original_replay", "exact_match": replay_check["exact_match"]}), flush=True)
    once = evaluate_variant("common_once", ["prag", "combine"], True)
    invariance = retrieval_invariance(run, once)
    _write(output / "retrieval_invariance.json", invariance)
    after = checkpoint_inventory(run)
    _write(output / "checkpoint_inventory_after.json", after)
    passed = before == after and replay_check["exact_match"] and invariance["passed"]
    _write(output / "verification.json", {
        "passed": passed, "all_original_checkpoint_and_metadata_hashes_unchanged": before == after,
        "original_sum_replay_exact": replay_check["exact_match"],
        "distinct_bank_predictions_unchanged": invariance["passed"],
        "replayed_primary_questions": 300, "training_steps_added": 0,
        "elapsed_seconds": time.monotonic() - started,
    })
    if not passed:
        raise ValueError("Frozen-checkpoint or retrieval invariance check failed")


if __name__ == "__main__":
    main()
