"""Audit completed P-RAG/Poly PopQA runs without loading a model backbone.

Official adapter tensors are inspected through safetensors metadata only. Poly
banks are loaded one at a time on CPU. The tokenizer and unmodified author
serialization code reconstruct the exact selected training inputs; no model
forward, generation, optimizer step, or CUDA operation is performed.
"""

import argparse
import copy
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import struct
from types import SimpleNamespace


MODEL_ALIAS = "qwen2.5-1.5b-instruct"
ROUTER_EPS = 1e-8


class VerificationFailure(ValueError):
    """A validation error carrying the partial machine-readable report."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def content_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _check(report, name, passed, **details):
    report["checks"][name] = {"passed": bool(passed), **details}
    return bool(passed)


def _require_files(report, label, paths):
    missing = [str(path) for path in paths if not path.is_file()]
    _check(report, label, not missing, expected=len(paths), missing=missing)
    if missing:
        raise VerificationFailure(
            f"Missing {len(missing)} required {label}; first: {missing[0]}", report
        )


def resolve_official_adapter_root(root, config):
    """Accept the relocated root, its offline folder, or the final total folder."""
    root = Path(root)
    relative = (
        Path(MODEL_ALIAS)
        / f"rank={config['rank']}_alpha={config['alpha']}"
        / "popqa"
        / f"lr={config['lr']}_epoch={config['epochs']}_direct"
        / f"aug_model={MODEL_ALIAS}"
        / "total"
    )
    candidates = (root / "offline" / relative, root / relative, root)
    matches = [path for path in candidates if (path / "data_0").is_dir()]
    if len(matches) != 1:
        raise FileNotFoundError(
            "Expected one official adapter tree containing data_0; searched: "
            + ", ".join(str(path) for path in candidates)
        )
    return matches[0]


def resolve_official_provenance(root, poly_run, config, explicit=None):
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"Missing official provenance: {path}")
        return path
    name = f"official_{config['epochs']}ep"
    candidates = [Path(root) / "provenance.json"]
    candidates.extend(
        base / name / "provenance.json"
        for base in (Path(poly_run).parent, Path(root).parent)
    )
    existing = list(dict.fromkeys(path.resolve() for path in candidates if path.is_file()))
    if len(existing) != 1:
        raise FileNotFoundError(
            "Cannot identify official run provenance. Pass --official-provenance "
            "with the official wrapper's provenance.json."
        )
    return existing[0]


def safetensors_inventory(path):
    """Read parameter shapes through safe_open/get_slice, never get_tensor."""
    from safetensors import safe_open

    path = Path(path)
    # Dtypes and payload byte lengths are also header metadata. Cross-check
    # shapes against safe_open so malformed files cannot pass as plain JSON.
    with path.open("rb") as source:
        prefix = source.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header: {path}")
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size > path.stat().st_size - 8:
            raise ValueError(f"Invalid safetensors header length: {path}")
        header = json.loads(source.read(header_size))
    shapes, dtypes, payload_bytes = {}, {}, 0
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            shape = list(handle.get_slice(key).get_shape())
            if shape != header[key]["shape"]:
                raise ValueError(f"Safetensors shape metadata differs: {path}/{key}")
            shapes[key] = shape
            dtypes[key] = header[key]["dtype"]
            begin, end = header[key]["data_offsets"]
            payload_bytes += end - begin
    return {
        "parameters": sum(math.prod(shape) for shape in shapes.values()),
        "tensor_count": len(shapes),
        "tensor_shapes": shapes,
        "tensor_dtypes": dtypes,
        "tensor_payload_bytes": payload_bytes,
        "serialized_bytes": path.stat().st_size,
        "shape_signature_sha256": content_hash(shapes),
    }


def tokenized_occurrence(encode, tokenizer, augment):
    """Recreate the author's post-truncation nonpadding IDs and loss targets."""
    ids = encode.get_train_data(
        MODEL_ALIAS, [copy.deepcopy(augment)], tokenizer, SimpleNamespace(with_cot=False)
    )
    original_lengths = [len(row) for row in ids]
    dataset = encode.TrainingData(copy.deepcopy(ids), tokenizer, max_length=3000)
    sequences, supervised_tokens = [], 0
    for row in dataset:
        tokens, mask, labels = (row[key] for key in ("input_ids", "attention_mask", "labels"))
        if not (len(tokens) == len(mask) == len(labels) == 3000):
            raise ValueError("Official training row does not have configured length 3000")
        length = sum(mask)
        if mask != [1] * length + [0] * (3000 - length):
            raise ValueError("Official training mask is not contiguous right padding")
        if labels[:length] != tokens[:length] or any(x != -100 for x in labels[length:]):
            raise ValueError("Official training labels differ from full-sequence LM")
        sequences.append(tokens[:length])
        supervised_tokens += sum(value != -100 for value in labels[1:])
    return {
        "rows": len(sequences),
        "nonpadding_tokens": sum(len(row) for row in sequences),
        "causal_lm_target_tokens": supervised_tokens,
        "original_tokens_before_truncation": sum(original_lengths),
        "truncated_rows": sum(length > 3000 for length in original_lengths),
        "nonpadding_token_ids_sha256": content_hash(sequences),
        "row_token_ids_sha256": [content_hash(row) for row in sequences],
    }


def router_diagnostics(state, document_ids):
    """Inspect known routing rows only; the stored fallback row is excluded."""
    import torch

    count = len(document_ids)
    route_records, factor_records, all_q, all_entropy, all_js = {}, {}, [], [], []
    finite = True
    for key, tensor in state.items():
        finite = finite and bool(torch.isfinite(tensor).all().item())
        if not finite:
            raise ValueError(f"Checkpoint contains nonfinite adaptation values: {key}")
        if key.endswith(".module_logits"):
            if tensor.ndim != 2 or tuple(tensor.shape) != (count + 1, 2):
                raise ValueError(f"Expected {count}+1 two-skill router rows: {key}")
            known = tensor[:count].detach().float()
            gates = known.sigmoid()
            weights = gates / (gates.sum(-1, keepdim=True) + ROUTER_EPS)
            q = weights[:, 0] - weights[:, 1]
            entropy = -(weights * weights.clamp_min(1e-30).log()).sum(-1)
            mean_weights = weights.mean(0)
            js = (
                weights
                * (weights.clamp_min(1e-30).log() - mean_weights.clamp_min(1e-30).log())
            ).sum(-1).mean()
            record = {
                "known_documents": count,
                "excluded_fallback_rows": 1,
                "mean_abs_q": q.abs().mean().item(),
                "q_std_across_documents": q.std(unbiased=False).item(),
                "q_min": q.min().item(),
                "q_max": q.max().item(),
                "mean_entropy_nats": entropy.mean().item(),
                "mean_normalized_entropy": (entropy / math.log(2)).mean().item(),
                "document_js_nats": js.item(),
                "known_sigmoid_saturation_count": (
                    (gates < 1e-4) | (gates > 1 - 1e-4)
                ).sum().item(),
            }
            route_records[key] = record
            all_q.extend(q.abs().tolist())
            all_entropy.extend((entropy / math.log(2)).tolist())
            all_js.append(js.item())
        elif key.rsplit(".", 1)[-1] in (
            "common_a", "common_b", "residual_a", "residual_b"
        ):
            value = tensor.detach().double()
            factor_records[key] = {
                "frobenius_norm": value.norm().item(),
                "rms": value.square().mean().sqrt().item(),
                "nonzero_elements": torch.count_nonzero(value).item(),
                "elements": value.numel(),
            }
    if not route_records:
        raise ValueError("Checkpoint has no saved document router tensors")
    b_factors = {
        key: value for key, value in factor_records.items()
        if key.endswith((".common_b", ".residual_b"))
    }
    return {
        "scope": "Post-training coordinates; routing variation alone does not establish useful QA routing.",
        "all_adaptation_tensors_finite": finite,
        "known_documents": count,
        "selectors": len(route_records),
        "excluded_fallback_rows_per_selector": 1,
        "mean_abs_q": sum(all_q) / len(all_q),
        "mean_normalized_entropy": sum(all_entropy) / len(all_entropy),
        "mean_document_js_nats": sum(all_js) / len(all_js),
        "b_factor_count": len(b_factors),
        "nonzero_b_factor_count": sum(x["nonzero_elements"] > 0 for x in b_factors.values()),
        "routing_by_layer": route_records,
        "factor_norms": factor_records,
    }


def _protocol_checks(report, config, provenance, modules, dataset_path, init_file):
    import torch

    expected_arguments = {
        "model_name": MODEL_ALIAS, "dataset": "popqa", "with_cot": False,
        "data_type": None,
        "sample": config["sample"], "augment_model": MODEL_ALIAS,
        "per_device_train_batch_size": config["batch_size"],
        "num_train_epochs": config["epochs"], "learning_rate": config["lr"],
        "lora_rank": config["rank"], "lora_alpha": config["alpha"],
        "max_new_tokens": config["max_new_tokens"],
    }
    observed = {
        key: provenance["arguments"].get(key) for key in expected_arguments
    }
    _check(report, "official_arguments_match", observed == expected_arguments,
           expected=expected_arguments, observed=observed)
    _check(report, "dataset_hash_matches_both_runs",
           file_hash(dataset_path) == config["dataset_sha256"] == provenance["dataset_sha256"])
    _check(report, "initial_peft_adapter_hash_matches_poly",
           file_hash(init_file) == config["initial_adapter_sha256"], sha256=file_hash(init_file))
    _check(report, "same_official_source",
           modules.source_sha256 == config["official_source_sha256"] == provenance["official_source_sha256"])
    source_checks = {
        name: file_hash(Path(__file__).parent / name) == expected
        for name, expected in config["source_sha256"].items()
    }
    _check(report, "poly_training_sources_unchanged", all(source_checks.values()), files=source_checks)
    versions = {
        name: value == provenance["versions"].get(name)
        for name, value in config["versions"].items()
    }
    _check(report, "same_recorded_package_versions", bool(versions) and all(versions.values()), versions=versions)
    current_versions = {
        name: importlib.metadata.version(name) for name in config["versions"]
    }
    _check(report, "validation_runtime_matches_recorded_versions",
           current_versions == config["versions"], versions=current_versions)
    defaults = inspect.signature(torch.optim.AdamW).parameters
    adamw = {
        name: defaults[name].default for name in ("betas", "eps", "weight_decay")
    }
    adamw["betas"] = list(adamw["betas"])
    shared = {
        "dtype": config["dtype"] == provenance["protocol"]["backbone_dtype"] == "float32",
        "seed": config["seed"] == provenance["protocol"]["seed"],
        "length": config["max_length"] == provenance["protocol"]["training_sequence_length"] == 3000,
        "optimizer_defaults": config["adamw"] == adamw,
        "no_gradient_clipping": config["gradient_clipping"] is None and provenance["protocol"]["gradient_clipping"] is None,
        "common_residual_lr": config["lr"] == config["residual_lr"],
        "dropout": config["dropout"] == 0,
        "batch_size": config["batch_size"] == 1,
        "order": config["shuffle"] is False,
        "poly_ieee_matmul_precision": config.get("float32_matmul_precision") == "highest",
    }
    _check(report, "shared_training_settings_match", all(shared.values()), settings=shared)
    model_files = provenance.get("model", {}).get("files_sha256", {})
    actual_model_files = {
        name: file_hash(Path(config["model"]) / name) == expected
        for name, expected in model_files.items()
    }
    _check(report, "same_local_model_metadata_and_tokenizer",
           bool(actual_model_files) and all(actual_model_files.values())
           and Path(config["model"]).resolve() == Path(provenance["model"]["path"]).resolve(),
           files=actual_model_files)
    report["protocol_comparison"] = {
        "shared": expected_arguments,
        "poly_only": {
            "method": "grouped common/residual Poly-2",
            "group_size": config["group_size"], "router_lr": config["router_lr"],
            "common_lr": config["lr"], "residual_lr": config["residual_lr"],
            "grouping": config["grouping"],
        },
        "float32_matmul_precision": {
            "poly_recorded": config.get("float32_matmul_precision"),
            "official_initial_provenance": provenance.get("protocol", {}).get(
                "float32_matmul_precision", "not recorded in initial provenance"
            ),
            "validation_process": torch.get_float32_matmul_precision(),
            "scope": "Poly must explicitly pin highest after importing MTTL. The official baseline precision must be supported by its separately recorded precision audit if absent from initial provenance.",
        },
        "intentional_differences": [
            "Independent per-occurrence adapters become two-skill document banks.",
            "Poly adds residual coordinates and document routing with its stated router LR.",
            "Shared parameters receive the group's sequences in the fixed recorded order.",
        ],
    }


def validate_popqa_run(
    official_root, official_offline_root, poly_run, init_adapter,
    *, official_provenance=None, include_router_diagnostics=True,
):
    # This process must not initialize CUDA while sibling training/evaluation
    # jobs are running. No model backbone is instantiated anywhere below.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from transformers import AutoTokenizer
    from .popqa_data import (
        dataset_manifest, document_occurrences, group_occurrences,
        load_official_modules, load_popqa,
    )

    report = {"passed": False, "checks": {}, "errors": []}
    try:
        poly_run = Path(poly_run)
        config = read_json(poly_run / "config.json")
        # The trainer deliberately uses json.dumps' default separators here.
        # Keep this identical rather than reusing compact content_hash().
        fingerprint = hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()
        ).hexdigest()
        data_path = Path(official_root) / "data_aug" / "popqa" / MODEL_ALIAS / "total.json"
        data = load_popqa(data_path, sample=config["sample"])
        occurrences = document_occurrences(data)
        groups = group_occurrences(occurrences, config["group_size"])
        expected_manifest = dataset_manifest(data_path, data, group_size=config["group_size"])
        recorded_manifest = read_json(poly_run / "dataset_manifest.json")
        manifest_keys = (
            "dataset_sha256", "selected_data_sha256", "question_count",
            "document_occurrences", "group_memberships", "grouping_sha256",
            "training_content_sha256", "benchmark_qa_in_grouping",
        )
        _check(report, "grouping_manifest_matches", all(
            expected_manifest[key] == recorded_manifest.get(key) for key in manifest_keys
        ))
        _check(report, "selected_question_count_matches", len(data) == config["questions"])
        official_tree = resolve_official_adapter_root(official_offline_root, config)
        official_weights = [
            official_tree / f"data_{doc['question_index']}" / f"passage_{doc['pid']}" / "adapter_model.safetensors"
            for doc in occurrences
        ]
        poly_directories = [poly_run / "banks" / f"bank_{index:03d}" for index in range(len(groups))]
        _require_files(report, "official_weights", official_weights)
        _require_files(report, "official_adapter_configs", [path.parent / "adapter_config.json" for path in official_weights])
        _require_files(report, "poly_checkpoints", [path / "adapter.pt" for path in poly_directories])
        _require_files(report, "poly_training_sidecars", [path / name for path in poly_directories for name in ("metrics.json", "initialization.json")])
        observed_official = set(official_tree.glob("data_*/passage_*/adapter_model.safetensors"))
        observed_poly = set((poly_run / "banks").glob("bank_*/adapter.pt"))
        _check(report, "official_checkpoint_count_exact", observed_official == set(official_weights), count=len(observed_official))
        _check(report, "poly_bank_count_exact", observed_poly == {path / "adapter.pt" for path in poly_directories}, count=len(observed_poly))
        provenance_path = resolve_official_provenance(
            official_offline_root, poly_run, config, official_provenance
        )
        provenance = read_json(provenance_path)
        modules = load_official_modules(official_root)
        init_path = Path(init_adapter)
        init_file = init_path / "adapter_model.safetensors" if init_path.is_dir() else init_path
        official_init = official_tree.parents[3] / "base_weight" / "adapter_model.safetensors"
        _require_files(report, "official_initial_adapter", [official_init])
        _check(report, "both_methods_use_same_initial_adapter_file",
               file_hash(official_init) == file_hash(init_file))
        init_record = provenance_path.parent / "init_timing.json"
        if init_record.is_file():
            recorded_init = read_json(init_record)
            _check(report, "initial_adapter_matches_official_creation_record",
                   recorded_init["initial_adapter"]["sha256"] == file_hash(init_file))
        _protocol_checks(report, config, provenance, modules, data_path, init_file)
        initial_inventory = safetensors_inventory(init_file)
        reference_shapes = initial_inventory["tensor_shapes"]
        report["scope"] = {
            "questions": len(data), "document_occurrences": len(occurrences),
            "poly_banks": len(groups), "epochs": config["epochs"],
            "official_adapter_directory": str(official_tree),
            "official_provenance": str(provenance_path),
            "dataset_sha256": file_hash(data_path),
            "poly_protocol_sha256": fingerprint,
            "gpu_used": False, "backbone_loaded": False,
        }

        tokenizer = AutoTokenizer.from_pretrained(config["model"], local_files_only=True)
        occurrence_records, token_mismatches = {}, []
        weights_bytes = config_bytes = official_parameters = payload_bytes = 0
        official_mismatches = []
        for doc, weight_path in zip(occurrences, official_weights):
            original = data[doc["question_index"]]["augment"][doc["pid"]]
            reconstructed = {
                "passage": doc["passage"],
                f"{MODEL_ALIAS}_rewrite": doc["rewrite"],
                f"{MODEL_ALIAS}_qa": doc["qa"],
            }
            official_tokens = tokenized_occurrence(modules.encode, tokenizer, original)
            poly_tokens = tokenized_occurrence(modules.encode, tokenizer, reconstructed)
            if official_tokens != poly_tokens:
                token_mismatches.append(doc["doc_id"])
            occurrence_records[doc["doc_id"]] = official_tokens
            inventory = safetensors_inventory(weight_path)
            adapter_config_path = weight_path.parent / "adapter_config.json"
            adapter = read_json(adapter_config_path)
            header_ok = (
                inventory["tensor_shapes"] == reference_shapes
                and set(inventory["tensor_dtypes"].values()) == {"F32"}
                and adapter.get("r") == config["rank"]
                and adapter.get("lora_alpha") == config["alpha"]
                and adapter.get("lora_dropout") == config["dropout"]
                and set(adapter.get("target_modules", [])) == {"gate_proj", "up_proj", "down_proj"}
                and adapter.get("bias") == "none"
                and not adapter.get("fan_in_fan_out", False)
                and not adapter.get("use_dora", False)
                and not adapter.get("use_rslora", False)
            )
            if not header_ok:
                official_mismatches.append(doc["doc_id"])
            weights_bytes += inventory["serialized_bytes"]
            config_bytes += adapter_config_path.stat().st_size
            official_parameters += inventory["parameters"]
            payload_bytes += inventory["tensor_payload_bytes"]
        _check(report, "official_and_poly_reconstructed_token_ids_identical", not token_mismatches, mismatches=token_mismatches)
        _check(report, "official_adapter_shapes_configs_and_fp32_match", not official_mismatches, mismatches=official_mismatches)
        report["training_inputs"] = {
            "scope": "Independently reconstructed post-truncation inputs. Historical training did not persist per-step token hashes; matching frozen serialization sources and saved exposure are checked separately.",
            "hash_encoding": "SHA256 of canonical compact JSON integer token-ID lists, including row boundaries/order.",
            "occurrences": occurrence_records,
            "rows_per_epoch": sum(row["rows"] for row in occurrence_records.values()),
            "nonpadding_tokens_per_epoch": sum(row["nonpadding_tokens"] for row in occurrence_records.values()),
            "causal_lm_target_tokens_per_epoch": sum(row["causal_lm_target_tokens"] for row in occurrence_records.values()),
            "truncated_rows": sum(row["truncated_rows"] for row in occurrence_records.values()),
            "ordered_occurrence_token_hashes_sha256": content_hash(occurrence_records),
        }
        report["training_inputs"].update({
            "optimizer_steps_per_method": report["training_inputs"]["rows_per_epoch"] * config["epochs"],
            "nonpadding_tokens_seen_per_method": report["training_inputs"]["nonpadding_tokens_per_epoch"] * config["epochs"],
        })

        bank_records, bank_mismatches, router_records = {}, {}, {}
        poly_parameters = poly_bytes = poly_tensor_bytes = 0
        reference_initialization_digest = None
        for index, (documents, directory) in enumerate(zip(groups, poly_directories)):
            bank_id = f"bank_{index:03d}"
            checkpoint_path = directory / "adapter.pt"
            saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            state, doc_ids = saved["state_dict"], [doc["doc_id"] for doc in documents]
            metrics = read_json(directory / "metrics.json")
            initialization = read_json(directory / "initialization.json")
            if reference_initialization_digest is None:
                reference_initialization_digest = initialization["reference_factors_sha256"]
            rows = sum(occurrence_records[doc]["rows"] for doc in doc_ids)
            tokens = sum(occurrence_records[doc]["nonpadding_tokens"] for doc in doc_ids)
            parameters = sum(value.numel() for value in state.values())
            factor_prefixes = [key.removesuffix(".common_a") for key in state if key.endswith(".common_a")]
            router_keys = [key for key in state if key.endswith(".module_logits")]
            shapes_ok = (
                bool(factor_prefixes)
                and len(router_keys) == len(factor_prefixes)
                and len(factor_prefixes) * 2 == initial_inventory["tensor_count"]
            )
            expected_state_keys = set(router_keys)
            for prefix in factor_prefixes:
                names = [prefix + "." + suffix for suffix in ("common_a", "common_b", "residual_a", "residual_b")]
                expected_state_keys.update(names)
                if any(name not in state for name in names):
                    shapes_ok = False
                    continue
                ac, bc, da, db = (state[name] for name in names)
                shapes_ok = shapes_ok and ac.shape == da.shape and bc.shape == db.shape and ac.ndim == bc.ndim == 2 and ac.shape[1] == bc.shape[0] == config["rank"]
            conditions = {
                "checkpoint_protocol": saved.get("protocol_sha256") == fingerprint,
                "checkpoint_data": saved.get("dataset_sha256") == config["dataset_sha256"],
                "checkpoint_method": saved.get("method") == "poly2cr",
                "checkpoint_rank_alpha": saved.get("rank") == config["rank"] and saved.get("alpha") == config["alpha"],
                "checkpoint_document_order": saved.get("doc_ids") == doc_ids,
                "factor_shapes": shapes_ok and set(state) == expected_state_keys,
                "fp32_adaptation": all(value.dtype == torch.float32 for value in state.values()),
                "parameter_budget": parameters == 2 * initial_inventory["parameters"] + 2 * len(factor_prefixes) * (len(doc_ids) + 1),
                "metrics_document_order": metrics["documents"] == doc_ids,
                "metrics_rows": metrics["rows_per_epoch"] == rows,
                "metrics_nonpadding_tokens": metrics["nonpadding_tokens_per_epoch"] == tokens,
                "metrics_padding": metrics["padded_tokens_per_epoch"] == rows * config["max_length"],
                "metrics_optimizer_steps": metrics["optimizer_steps"] == rows * config["epochs"],
                "metrics_epochs": metrics["epochs"] == config["epochs"] == len(metrics["mean_epoch_losses"]),
                "metrics_finite_losses": all(math.isfinite(value) for value in metrics["mean_epoch_losses"]),
                "metrics_parameter_count": metrics["trainable_parameters"] == parameters,
                "metrics_checkpoint_bytes": metrics["checkpoint_bytes"] == checkpoint_path.stat().st_size,
                "same_peft_initial_reference": initialization["reference_factors_sha256"] == reference_initialization_digest,
                "initial_common_matches_peft": initialization["max_common_A_abs_error_vs_reference"] == initialization["max_common_B_abs_error_vs_reference"] == 0,
                "finite_adaptation": all(torch.isfinite(value).all().item() for value in state.values()),
            }
            if not all(conditions.values()):
                bank_mismatches[bank_id] = [name for name, passed in conditions.items() if not passed]
            bank_records[bank_id] = {
                "passed": all(conditions.values()), "checks": conditions,
                "documents": doc_ids, "rows_per_epoch": rows,
                "nonpadding_tokens_per_epoch": tokens,
                "optimizer_steps": rows * config["epochs"],
                "nonpadding_row_hashes_in_training_order_sha256": content_hash([
                    occurrence_records[doc]["row_token_ids_sha256"] for doc in doc_ids
                ]),
                "adaptation_parameters": parameters,
            }
            if include_router_diagnostics:
                router_records[bank_id] = router_diagnostics(state, doc_ids)
            poly_parameters += parameters
            poly_bytes += checkpoint_path.stat().st_size
            poly_tensor_bytes += sum(value.numel() * value.element_size() for value in state.values())
            del saved, state
        _check(report, "all_poly_banks_match_protocol_and_exposure", not bank_mismatches, mismatches=bank_mismatches)
        report["poly_banks"] = bank_records
        report["router_diagnostics"] = {
            "included": include_router_diagnostics,
            "normalization": "sigmoid(logits) / (sum(sigmoid(logits)) + 1e-8); known rows only",
            "banks": router_records,
        }
        report["storage"] = {
            "scope": "Adaptation only; frozen backbone excluded. MB uses 1,000,000 bytes.",
            "official": {
                "document_adapters": len(official_weights),
                "parameters_per_adapter": initial_inventory["parameters"],
                "adaptation_parameters": official_parameters,
                "tensor_payload_bytes": payload_bytes,
                "weights_only_bytes": weights_bytes,
                "adapter_config_json_bytes": config_bytes,
                "weights_plus_adapter_config_bytes": weights_bytes + config_bytes,
                "initial_adapter_bytes_separate_not_in_totals": init_file.stat().st_size,
                "shape_signature_sha256": initial_inventory["shape_signature_sha256"],
                "tensor_count_per_adapter": initial_inventory["tensor_count"],
            },
            "poly": {
                "banks": len(groups), "adaptation_parameters": poly_parameters,
                "tensor_payload_bytes": poly_tensor_bytes,
                "adapter_pt_bytes_including_reconstruction_metadata": poly_bytes,
            },
            "parameter_reduction_fraction": 1 - poly_parameters / official_parameters,
            "tensor_payload_reduction_fraction": 1 - poly_tensor_bytes / payload_bytes,
            "serialized_reduction_vs_official_weights_only": 1 - poly_bytes / weights_bytes,
            "serialized_reduction_vs_official_weights_and_config": 1 - poly_bytes / (weights_bytes + config_bytes),
        }
        report["passed"] = all(value["passed"] for value in report["checks"].values())
        return report
    except VerificationFailure:
        raise
    except Exception as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
        raise VerificationFailure(str(error), report) from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--official-offline-root", type=Path, required=True)
    parser.add_argument("--poly-run", type=Path, required=True)
    parser.add_argument("--init-adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--official-provenance", type=Path)
    parser.add_argument("--skip-router-diagnostics", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = validate_popqa_run(
            args.official_root, args.official_offline_root, args.poly_run,
            args.init_adapter, official_provenance=args.official_provenance,
            include_router_diagnostics=not args.skip_router_diagnostics,
        )
    except VerificationFailure as error:
        report = error.report
        if str(error) not in report["errors"]:
            report["errors"].append(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    failures = [name for name, check in report["checks"].items() if not check["passed"]]
    print(json.dumps({"passed": report["passed"], "failed_checks": failures,
                      "errors": report["errors"], "report": str(args.output)}))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
