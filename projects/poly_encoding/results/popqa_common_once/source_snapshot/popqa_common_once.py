"""Inference-only common-once control for the trained query-triplet Poly banks."""

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path
import time

import torch

from . import retrieved_poly


_ORIGINAL_MERGE = retrieved_poly.merged_common_residual_factors


def common_once_factors(common_a, common_b, residual_a, residual_b, q):
    """Change k*AcBc to AcBc; retain both route moments and the original scale.

    Sum(W_d) = k AcBc + sum(q)(AcDb + DaBc) + sum(q²) DaDb.
    This control replaces only the coefficient k by one, per retrieved bank.
    """
    a, b = _ORIGINAL_MERGE(common_a, common_b, residual_a, residual_b, q)
    q = torch.as_tensor(q, dtype=common_a.dtype, device=common_a.device)
    if q.numel() == 1:
        return a, b
    rank = common_a.shape[1]
    top = common_b + q.sum() * residual_b
    return a, torch.cat((top, b[rank:]), dim=0)


@contextmanager
def common_once_merge():
    """Use common-once factor preparation without modifying any stored tensor."""
    previous = retrieved_poly.merged_common_residual_factors
    retrieved_poly.merged_common_residual_factors = common_once_factors
    try:
        yield
    finally:
        retrieved_poly.merged_common_residual_factors = previous


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def checkpoint_inventory(run):
    config = json.loads((run / "config.json").read_text())
    manifest = json.loads((run / "dataset_manifest.json").read_text())
    paths = sorted((run / "banks").glob("bank_*/adapter.pt"))
    if config["group_size"] != 3 or len(paths) != config["questions"]:
        raise ValueError("Expected a complete trained query-triplet run")
    if len(manifest["group_memberships"]) != len(paths):
        raise ValueError("Bank manifest/count mismatch")
    files = paths + [run / name for name in ("config.json", "dataset_manifest.json", "training.jsonl")]
    return {
        str(path.relative_to(run)): {"bytes": path.stat().st_size, "sha256": _sha(path)}
        for path in files
    }


def replay_comparison(run, output):
    old_path = run / "prag_predictions.json"
    new_path = output / "prag_predictions.json"
    old = json.loads(old_path.read_text())
    new = json.loads(new_path.read_text())
    if len(old) != 300 or len(new) != 300:
        raise ValueError("Original-sum replay must cover all 300 questions")
    fields = ("test_id", "question", "answer", "text", "retrieval", "eval_predict", "em", "f1", "prec", "recall")
    differences = [
        {"test_id": a["test_id"], "fields": [key for key in fields if a.get(key) != b.get(key)]}
        for a, b in zip(old, new)
        if any(a.get(key) != b.get(key) for key in fields)
    ]
    result = {
        "questions": 300, "fields": list(fields), "differences": differences,
        "exact_match": not differences,
        "previous_predictions_sha256": _sha(old_path),
        "replayed_predictions_sha256": _sha(new_path),
    }
    _write(output / "replay_check.json", result)
    if differences:
        raise ValueError("Original-sum replay differs; inspect replay_check.json")
    return result


def main(argv=None):
    from . import popqa_query_banks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--init-adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.run = args.run.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.run == args.output_dir or args.run in args.output_dir.parents:
        raise ValueError("Keep ablation output outside the original training run")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Ablation output directory must be new or empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.run / "config.json").read_text())
    for name, expected in config["source_sha256"].items():
        if _sha(Path(__file__).parent / name) != expected:
            raise ValueError(f"Frozen training/evaluation source changed: {name}")
    started = time.monotonic()
    before = checkpoint_inventory(args.run)
    _write(args.output_dir / "checkpoint_inventory_before.json", before)
    _write(args.output_dir / "ablation.json", {
        "training_run": str(args.run), "training_config_sha256": _sha(args.run / "config.json"),
        "checkpoint_count": config["questions"], "training_steps_added": 0,
        "scope": "Inference only; identical trained factors and document routing",
        "original_update": "k AcBc + sum(q)(AcDb+DaBc) + sum(q^2)DaDb",
        "common_once_update": "AcBc + sum(q)(AcDb+DaBc) + sum(q^2)DaDb",
        "changed_coefficient": "Pure common AcBc count: 3 to 1 within each query bank",
        "unchanged": ["backbone", "factor tensors", "router tensors", "retrieval", "prompts", "scoring", "greedy decoding", "alpha/rank scaling", "cross terms", "residual-squared term"],
        "new_source_sha256": {"popqa_common_once.py": _sha(__file__)},
        "configuration_note": "Per-variant config.json remains the frozen training configuration; inference change is recorded here",
    })

    def evaluate_variant(name, methods, once):
        directory = args.output_dir / name
        directory.mkdir()
        (directory / "banks").symlink_to(args.run / "banks", target_is_directory=True)
        forwarded = [
            "--official-root", str(args.official_root.resolve()),
            "--model", config["model"], "--init-adapter", str(args.init_adapter.resolve()),
            "--output-dir", str(directory), "--phase", "evaluate",
            "--sample", str(config["sample"]), "--epochs", str(config["epochs"]),
            "--lr", str(config["lr"]), "--router-lr", str(config["router_lr"]),
            "--seed", str(config["seed"]), "--inference-methods", *methods,
        ]
        if once:
            with common_once_merge():
                popqa_query_banks.main(forwarded)
        else:
            popqa_query_banks.main(forwarded)
        if json.loads((directory / "config.json").read_text()) != config:
            raise ValueError(f"Non-merge configuration changed for {name}")
        gc.collect()
        torch.cuda.empty_cache()
        return directory

    replay = evaluate_variant("original_sum_replay", ["prag"], False)
    replay_check = replay_comparison(args.run, replay)
    print(json.dumps({"event": "original_replay", "exact_match": replay_check["exact_match"]}), flush=True)
    evaluate_variant("common_once", ["prag", "combine"], True)
    after = checkpoint_inventory(args.run)
    _write(args.output_dir / "checkpoint_inventory_after.json", after)
    unchanged = before == after
    _write(args.output_dir / "verification.json", {
        "passed": unchanged and replay_check["exact_match"],
        "all_original_checkpoint_and_metadata_hashes_unchanged": unchanged,
        "original_sum_replay_exact": replay_check["exact_match"],
        "replayed_primary_questions": 300, "training_steps_added": 0,
        "elapsed_seconds": time.monotonic() - started,
    })
    if not unchanged:
        raise ValueError("Original checkpoints or training metadata changed during inference")


if __name__ == "__main__":
    main()
