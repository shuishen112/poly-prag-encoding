"""Frozen-route causal probes, retaining one common update per retrieved bank."""

import argparse
from dataclasses import replace
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import time

import torch

from .popqa_common_once import _sha, _write, common_once_merge


def random_donor_map(document_ids, seed):
    docs = list(document_ids)
    if len(docs) < 2 or len(set(docs)) != len(docs):
        raise ValueError("Derangements require at least two unique documents")
    rng = random.Random(seed)
    while True:
        donors = rng.sample(docs, len(docs))
        if all(a != b for a, b in zip(docs, donors)):
            return dict(zip(docs, donors))


def transform_bank(bank, mode, donor_map=None):
    """Share all frozen factor tensors and replace only detached route values."""
    if mode == "native":
        return bank
    if mode not in ("common_only", "bank_mean", "permute"):
        raise ValueError(f"Unknown route intervention: {mode}")
    docs = bank.document_ids
    if mode == "permute" and (
        not isinstance(donor_map, dict) or set(donor_map) != set(docs)
        or set(donor_map.values()) != set(docs)
    ):
        raise ValueError("A route permutation must be a bijection over bank documents")
    layers = {}
    for name, layer in bank.layers.items():
        if mode == "common_only":
            q = dict.fromkeys(docs, 0.0)
        elif mode == "bank_mean":
            mean = sum(layer.q_by_document[doc] for doc in docs) / len(docs)
            q = dict.fromkeys(docs, mean)
        else:
            q = {doc: layer.q_by_document[donor_map[doc]] for doc in docs}
        layers[name] = replace(layer, q_by_document=q)
    return replace(bank, layers=layers)


def q_digest(banks):
    values = {
        key: {name: dict(layer.q_by_document) for name, layer in bank.layers.items()}
        for key, bank in banks.items()
    }
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def inventory(run):
    files = sorted((run / "banks").glob("bank_*/adapter.pt"))
    files += [run / name for name in ("config.json", "dataset_manifest.json", "training.jsonl")]
    return {str(path.relative_to(run)): {"bytes": path.stat().st_size, "sha256": _sha(path)} for path in files}


def native_replay_check(reference_path, prediction_path, expected_questions=300):
    """Compare serialized records on both sides, including retrieval JSON types."""
    reference = json.loads(Path(reference_path).read_text())
    predictions = json.loads(Path(prediction_path).read_text())
    differences = [i for i, (a, b) in enumerate(zip(reference, predictions)) if a != b]
    return {
        "passed": len(reference) == len(predictions) == expected_questions and not differences,
        "questions": len(predictions), "differing_test_ids": differences,
        "prediction_sha256": _sha(prediction_path), "reference_sha256": _sha(reference_path),
    }


def main(argv=None):
    from .case_study import restore_adapter_checkpoint
    from .popqa_data import load_official_modules, load_popqa
    from .popqa_evaluate import positional_generate_compat
    from .popqa_study import MODEL_ALIAS, pin_float32_precision
    from .retrieved_poly import capture_common_residual_bank, retrieved_common_residual

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "official-root", "reference-predictions", "routes-export", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--study", choices=("hash10", "query3"), required=True)
    parser.add_argument("--intervention-maps", type=Path)
    parser.add_argument("--resume-native", action="store_true", help="Reuse this study's completed native replay after verifying files, configuration, hashes and routes")
    args = parser.parse_args(argv)
    run, output = args.run.resolve(), args.output_dir.resolve()
    if run == output or run in output.parents:
        raise ValueError("Keep probe output outside the frozen run")
    if output.exists() and any(output.iterdir()) and not args.resume_native:
        raise FileExistsError("Probe output directory must be new or empty")
    protocol_path = Path(__file__).with_name("topic_probe_protocol.json")
    protocol = json.loads(protocol_path.read_text())
    config = json.loads((run / "config.json").read_text())
    manifest = json.loads((run / "dataset_manifest.json").read_text())
    export = json.loads(args.routes_export.read_text())["runs"][args.study]
    if export["config_sha256"] != _sha(run / "config.json"):
        raise ValueError("Export/config mismatch")
    for name, expected in config["source_sha256"].items():
        if _sha(Path(__file__).parent / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    arm_names = protocol["causal"][f"{args.study}_arms"]
    semantic_maps = {}
    if args.study == "hash10":
        if args.intervention_maps is None:
            raise ValueError("Hash10 requires prespecified semantic donor maps")
        semantic_maps = json.loads(args.intervention_maps.read_text())["hash10"]
    plans = {}
    for arm in arm_names:
        donors = {}
        for i, docs in enumerate(manifest["group_memberships"]):
            bank_id = f"bank_{i:03d}"
            if arm.startswith("shuffle_"):
                donors[bank_id] = random_donor_map(docs, int(arm.split("_")[1]) * 10000 + i)
            elif arm in ("topic_near", "topic_far"):
                donors[bank_id] = semantic_maps[arm][bank_id]
        plans[arm] = {"mode": "permute" if donors else arm, "donor_maps": donors}
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    before = inventory(run)
    if args.resume_native:
        prior_protocol = json.loads((output / "protocol.json").read_text())
        prior_inventory = json.loads((output / "checkpoint_inventory_before.json").read_text())
        if prior_inventory != before or prior_protocol["frozen_training_config"] != config or prior_protocol["preregistered_protocol_sha256"] != _sha(protocol_path):
            raise ValueError("Resume would change checkpoint contents or study protocol")
        if json.loads((output / "arm_plans.json").read_text()) != plans:
            raise ValueError("Resume would change route interventions")
        if prior_protocol["reference_predictions_sha256"] != _sha(args.reference_predictions) or prior_protocol["routes_export_sha256"] != _sha(args.routes_export):
            raise ValueError("Resume inputs differ")
        for name, expected in prior_protocol["new_source_sha256"].items():
            source = output / "source_provenance/topic_probe_run_native.py" if name == "topic_probe_run.py" else Path(__file__).parent / name
            if _sha(source) != expected:
                raise ValueError(f"Native execution source unavailable or changed: {name}")
        replay = native_replay_check(args.reference_predictions, output / "arms/native/predictions.json")
        if not replay["passed"]:
            raise ValueError("Cannot reuse a genuinely different native prediction")
        if any((output / "arms" / arm).exists() for arm in arm_names if arm != "native"):
            raise ValueError("This recovery only reuses a completed native arm")
        _write(output / "protocol_initial.json", prior_protocol)
        _write(output / "execution_amendment.json", {
            "reason": "Corrected comparison of in-memory tuple retrievals with JSON list retrievals; native serialized predictions were already byte-identical to the frozen reference. No inference, routing, model or semantic-analysis setting changed.",
            "native_source_sha256": prior_protocol["new_source_sha256"]["topic_probe_run.py"],
            "continuation_source_sha256": _sha(__file__), "reused_native_predictions_sha256": replay["prediction_sha256"],
            "native_questions_reused_from_this_study": 300, "training_steps_added": 0,
        })
    _write(output / "checkpoint_inventory_before.json", before)
    _write(output / "arm_plans.json", plans)
    _write(output / "protocol.json", {
        "study": args.study, "training_steps_added": 0, "frozen_training_config": config,
        "preregistered_protocol": protocol, "preregistered_protocol_sha256": _sha(protocol_path),
        "reference_predictions": str(args.reference_predictions), "reference_predictions_sha256": _sha(args.reference_predictions),
        "routes_export_sha256": _sha(args.routes_export),
        "intervention_maps_sha256": _sha(args.intervention_maps) if args.intervention_maps else None,
        "new_source_sha256": {name: _sha(Path(__file__).parent / name) for name in ("topic_probe_run.py", "popqa_common_once.py", "popqa_evaluate.py")},
        "package_versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "numpy")},
    })
    modules = load_official_modules(args.official_root)
    if modules.source_sha256 != config["official_source_sha256"]:
        raise ValueError("Official source differs from frozen training protocol")
    modules.utils.get_model_path = lambda name: config["model"] if name == MODEL_ALIAS else name
    data_path = args.official_root / "data_aug/popqa" / MODEL_ALIAS / "total.json"
    if _sha(data_path) != config["dataset_sha256"]:
        raise ValueError("Dataset changed")
    data = load_popqa(data_path, expected_questions=300)
    pin_float32_precision()
    base, tokenizer, generation_config = modules.utils.get_model(MODEL_ALIAS, max_new_tokens=20)
    base.requires_grad_(False)
    banks, doc_bank = {}, {}
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    export_rounding = []
    for i, docs in enumerate(manifest["group_memberships"]):
        bank_id = f"bank_{i:03d}"
        path = run / "banks" / bank_id / "adapter.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["protocol_sha256"] != fingerprint or checkpoint["doc_ids"] != docs:
            raise ValueError(f"Frozen checkpoint mismatch: {bank_id}")
        model = restore_adapter_checkpoint(base, path, config["dataset_sha256"]).eval()
        pin_float32_precision()
        bank = capture_common_residual_bank(model)
        record = export["banks"][i]
        names = sorted(bank.layers)
        actual_q = [[bank.layers[name].q_by_document[doc] for name in names] for doc in docs]
        max_abs_rounding = max(abs(a - b) for actual, saved in zip(actual_q, record["q"]) for a, b in zip(actual, saved))
        if max_abs_rounding > 5e-7 or record["checkpoint_sha256"] != before[f"banks/{bank_id}/adapter.pt"]["sha256"]:
            raise ValueError(f"Captured routes differ from frozen export at {bank_id}")
        export_rounding.append({"bank": bank_id, "cpu_export_vs_cuda_capture_max_abs": max_abs_rounding})
        banks[bank_id] = bank
        doc_bank.update(dict.fromkeys(docs, bank_id))
        if i + 1 != len(manifest["group_memberships"]):
            model.clear_experts()
            del model
        if (i + 1) % 25 == 0:
            print(json.dumps({"event": "load", "banks": i + 1}), flush=True)
    _write(output / "route_export_rounding.json", {"scope": "CPU checkpoint-logit sigmoid versus native CUDA sigmoid; inference always uses captured native CUDA routes", "absolute_tolerance": 5e-7, "maximum_absolute_difference": max(row["cpu_export_vs_cuda_capture_max_abs"] for row in export_rounding), "banks": export_rounding})
    original_q_digest = q_digest(banks)
    arm_metrics = {}
    with positional_generate_compat(), common_once_merge():
        for arm in arm_names:
            plan = plans[arm]
            arm_banks = {key: transform_bank(bank, plan["mode"], plan["donor_maps"].get(key)) for key, bank in banks.items()}
            directory = output / "arms" / arm
            if arm == "native" and args.resume_native:
                replay = native_replay_check(args.reference_predictions, directory / "predictions.json")
                metrics = json.loads((directory / "metrics.json").read_text())
                if not replay["passed"] or metrics["q_digest"] != q_digest(arm_banks):
                    raise ValueError("Reused native results or actual CUDA routes differ")
                _write(output / "native_replay.json", replay)
                arm_metrics[arm] = metrics
                print(json.dumps({"event": "reused_exact_native", **metrics}), flush=True)
                del arm_banks
                continue
            directory.mkdir(parents=True)
            rows, arm_start = [], time.monotonic()
            for i, row in enumerate(data):
                retrieval = [(doc_bank[f"q{i:04d}_p{pid}"], f"q{i:04d}_p{pid}") for pid in range(3)]
                with retrieved_common_residual(model, arm_banks, retrieval):
                    text = modules.utils.predict(model, tokenizer, generation_config, row["question"], with_cot=False, passages=None)
                rows.append({"test_id": i, "question": row["question"], "answer": row["answer"], "text": text, "retrieval": retrieval, **modules.utils.evaluate(text, row["answer"], False)})
                _write(directory / "predictions.json", rows)
                if (i + 1) % 25 == 0:
                    print(json.dumps({"event": "evaluate", "arm": arm, "questions": i + 1}), flush=True)
            metrics = {key: sum(float(row[key]) for row in rows) / 300 for key in ("em", "f1", "prec", "recall")}
            metrics.update(n=300, arm=arm, elapsed_seconds=time.monotonic() - arm_start, q_digest=q_digest(arm_banks))
            _write(directory / "metrics.json", metrics)
            arm_metrics[arm] = metrics
            if arm == "native":
                replay = native_replay_check(args.reference_predictions, directory / "predictions.json")
                _write(output / "native_replay.json", replay)
                if not replay["passed"]:
                    raise ValueError("Native replay differs; other interventions were not run")
            if q_digest(banks) != original_q_digest:
                raise ValueError("Original captured routes changed")
            print(json.dumps({"event": "arm_complete", **metrics}), flush=True)
            del arm_banks
    model.clear_experts()
    after = inventory(run)
    _write(output / "checkpoint_inventory_after.json", after)
    passed = before == after and q_digest(banks) == original_q_digest
    _write(output / "summary_metrics.json", arm_metrics)
    _write(output / "verification.json", {"passed": passed, "checkpoint_and_training_metadata_unchanged": before == after, "original_route_snapshots_unchanged": q_digest(banks) == original_q_digest, "native_replay_exact": True, "native_reused_from_this_study": args.resume_native, "questions_per_arm": 300, "arms_completed": list(arm_metrics), "training_steps_added": 0, "elapsed_seconds": time.monotonic() - started})
    if not passed:
        raise ValueError("Frozen-file/route invariance failed")


if __name__ == "__main__":
    main()
