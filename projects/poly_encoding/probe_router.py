"""Post-training router gradients and inference-only routing ablations.

No optimizer is constructed or stepped. Uniform/permuted routing scores are
checkpoint diagnostics, not additional independently trained model results.
"""

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import math
from pathlib import Path
from types import SimpleNamespace

from .case_study import (
    adapter_state,
    clip_common_residual_gradients,
    evaluate,
    restore_adapter_checkpoint,
    tokenize_training,
    write_json,
)
from .data import dataset_sha256, load_case_data, summarize_predictions, training_rows


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def distribution(values):
    available = sorted(value for value in values if value is not None)
    if not available:
        return {
            "n": 0,
            "unavailable": len(values),
            "mean": None,
            "p95": None,
            "max": None,
        }
    position = 0.95 * (len(available) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return {
        "n": len(available),
        "unavailable": len(values) - len(available),
        "mean": sum(available) / len(available),
        "p95": available[lower]
        + (position - lower) * (available[upper] - available[lower]),
        "max": available[-1],
    }


def selectors(model):
    result, seen = [], set()
    for container in model.experts_containers:
        selector = container.selector
        selector = getattr(selector, "selector_instance", selector)
        if id(selector) not in seen:
            seen.add(id(selector))
            result.append(selector)
    return result


def clear_routing_cache(model):
    for selector in selectors(model):
        selector.forward_cache = None
        selector._calls_counter = 0


def router_snapshot(model, doc_ids):
    result = []
    for selector in selectors(model):
        if list(selector.config.task_names) != doc_ids:
            raise ValueError("Router task IDs/order must match the fixture")
        parameter = selector.module_logits
        if (
            parameter.ndim != 2
            or parameter.shape[0] < len(doc_ids)
            or parameter.shape[1] != 2
        ):
            raise ValueError("Expected two-skill, n_splits=1 router logits")
        result.append((selector, parameter.detach().clone()))
    return result


def set_router_condition(model, snapshot, condition, n_tasks):
    import torch

    with torch.no_grad():
        for selector, original in snapshot:
            selector.module_logits.copy_(original)
            if condition == "uniform":
                selector.module_logits.zero_()
            elif condition == "cyclic_permuted":
                # Every known task consistently receives the next task's route.
                # The unused fallback row, when present, remains unchanged.
                order = torch.arange(n_tasks, device=original.device).roll(-1)
                selector.module_logits[:n_tasks].copy_(
                    original[:n_tasks].index_select(0, order)
                )
            elif condition != "learned":
                raise ValueError(f"Unknown router condition: {condition}")
    clear_routing_cache(model)


def factor_perturbations(model, doc_ids):
    """Measure q-scaled residuals; small q alone does not establish a dead router."""
    import torch

    records, a_ratios, b_ratios, abs_q = {}, [], [], []
    known_logits, sigmoid_values, weight_sums = [], [], []
    with torch.no_grad():
        for container in model.experts_containers:
            weights = container.selector._get_weights(task_names=doc_ids)[:, 0]
            logits = container.selector.module_logits[: len(doc_ids)].detach().float()
            known_logits.extend(logits.flatten().cpu().tolist())
            sigmoid_values.extend(logits.sigmoid().flatten().cpu().tolist())
            weight_sums.extend(weights.sum(-1).detach().float().cpu().tolist())
            q = (weights[:, 0] - weights[:, 1]).detach().float().cpu().tolist()
            factors = {
                "common_A": container.common_a,
                "common_B": container.common_b,
                "residual_A": container.residual_a,
                "residual_B": container.residual_b,
            }
            norms = {
                name: value.detach().double().norm().item()
                for name, value in factors.items()
            }
            rms = {
                name: norms[name] / math.sqrt(value.numel())
                for name, value in factors.items()
            }
            per_document = {}
            for doc_id, value in zip(doc_ids, q):
                a = (
                    abs(value) * norms["residual_A"] / norms["common_A"]
                    if norms["common_A"]
                    else None
                )
                b = (
                    abs(value) * norms["residual_B"] / norms["common_B"]
                    if norms["common_B"]
                    else None
                )
                a_ratios.append(a)
                b_ratios.append(b)
                abs_q.append(abs(value))
                per_document[doc_id] = {
                    "q": value,
                    "q_scaled_residual_A_over_common_A": a,
                    "q_scaled_residual_B_over_common_B": b,
                }
            records[container.layer_name] = {
                "factor_frobenius_norms": norms,
                "factor_rms": rms,
                "zero_common_A_denominator": norms["common_A"] == 0,
                "zero_common_B_denominator": norms["common_B"] == 0,
                "documents": per_document,
            }
    return {
        "scope": "Factor-coordinate diagnostics, not a direct measure of answer quality or delta-W importance. Gauge/scaling and cross terms matter.",
        "absolute_q": distribution(abs_q),
        "q_scaled_residual_A_over_common_A": distribution(a_ratios),
        "q_scaled_residual_B_over_common_B": distribution(b_ratios),
        "router_numerics": {
            "scope": "Known task rows only; the unused fallback row is excluded",
            "known_logit_min": min(known_logits),
            "known_logit_max": max(known_logits),
            "sigmoid_saturation_fraction_below_1e_minus4_or_above_1_minus_1e_minus4": sum(
                value < 1e-4 or value > 1 - 1e-4 for value in sigmoid_values
            )
            / len(sigmoid_values),
            "normalized_weight_sum_min": min(weight_sums),
            "normalized_weight_sum_max": max(weight_sums),
        },
        "per_layer": records,
    }


def gradient_stats(parameters):
    import torch

    squared, nonzero, elements, maximum = 0.0, 0, 0, 0.0
    for parameter in parameters:
        elements += parameter.numel()
        if parameter.grad is not None:
            gradient = parameter.grad.detach()
            squared += gradient.double().square().sum().item()
            nonzero += int(torch.count_nonzero(gradient).item())
            maximum = max(maximum, gradient.abs().max().item())
    return {
        "l2": math.sqrt(squared),
        "max_abs": maximum,
        "nonzero_elements": nonzero,
        "elements": elements,
        "nonzero_fraction": nonzero / elements if elements else None,
    }


def gradient_probe(model, tokenizer, documents, config, device):
    """Four fixed post-training examples; this is not a training-history trace."""
    import torch
    from .common_residual import parameter_groups

    encoded = tokenize_training(
        tokenizer,
        training_rows(documents),
        config["max_length"],
        config["prompt_format"],
    )
    # Exactly [1, 14, 27, 39] for the fixed 40-row fixture. For a custom corpus,
    # preserve the predeclared fractions, clamp, and remove duplicate indices.
    indices = sorted(
        {
            min(len(encoded) - 1, max(0, math.floor(fraction * (len(encoded) - 1))))
            for fraction in (1 / 39, 14 / 39, 27 / 39, 1.0)
        }
    )
    groups = parameter_groups(model)
    probes = []
    model.train()
    try:
        for index in indices:
            row = encoded[index]
            model.zero_grad(set_to_none=True)
            clear_routing_cache(model)
            ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=device)
            output = model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                labels=ids.clone(),
                task_names=[row["doc_id"]],
                use_cache=False,
            )
            if not torch.isfinite(output.loss):
                raise RuntimeError("Nonfinite post-training gradient-probe loss")
            output.loss.backward()
            before = {
                name: gradient_stats(parameters) for name, parameters in groups.items()
            }
            selected_nonzero = selected_elements = 0
            for selector in selectors(model):
                task_index = selector.config.task_names.index(row["doc_id"])
                gradient = selector.module_logits.grad
                selected_elements += selector.module_logits[task_index].numel()
                if gradient is not None:
                    selected_nonzero += int(
                        torch.count_nonzero(gradient[task_index]).item()
                    )
            specialization_before = gradient_stats(
                groups["residual"] + groups["router"]
            )["l2"]
            clip_norms = clip_common_residual_gradients(groups, max_norm=1.0)
            after = {
                name: gradient_stats(parameters) for name, parameters in groups.items()
            }
            specialization_after = gradient_stats(
                groups["residual"] + groups["router"]
            )["l2"]
            probes.append(
                {
                    "training_row_index": index,
                    "doc_id": row["doc_id"],
                    "kind": row["kind"],
                    "tokens": len(row["input_ids"]),
                    "full_sequence_loss": output.loss.detach().float().item(),
                    "preclip": before,
                    "postclip": after,
                    "actual_clipper_norms": clip_norms,
                    "specialization_clip_scale": specialization_after
                    / specialization_before
                    if specialization_before
                    else 1.0,
                    "specialization_was_clipped": clip_norms[
                        "specialization_grad_norm_before_clip"
                    ]
                    > 1.0,
                    "selected_document_router_gradient_nonzero_fraction": selected_nonzero
                    / selected_elements
                    if selected_elements
                    else None,
                }
            )
            del output
    finally:
        model.zero_grad(set_to_none=True)
        clear_routing_cache(model)
        model.eval()
    return {
        "scope": "Post-training gradient probes at four predeclared training rows; no optimizer is created or stepped. These values do not establish the entire training gradient history.",
        "predeclared_indices_for_40_rows": [1, 14, 27, 39],
        "actual_indices": indices,
        "inactive_task_router_rows_note": "A single-document row only activates its own task's router coordinates; zeros in other task rows are expected.",
        "probes": probes,
    }


def compare_predictions(candidate, reference):
    if len(candidate) != len(reference):
        raise ValueError("Prediction/reference lengths differ")
    changed = []
    gained = lost = 0
    for actual, expected in zip(candidate, reference):
        if (actual["doc_id"], actual["question_id"]) != (
            expected["doc_id"],
            expected["question_id"],
        ):
            raise ValueError("Prediction question IDs/order differ")
        if actual["prediction"] != expected["prediction"]:
            changed.append(
                {"doc_id": actual["doc_id"], "question_id": actual["question_id"]}
            )
        gained += int(actual["em"] > expected["em"])
        lost += int(actual["em"] < expected["em"])
    return {
        "raw_prediction_changes": len(changed),
        "changed_question_ids": changed,
        "new_exact_correct": gained,
        "lost_exact_correct": lost,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--run", action="append", required=True, metavar="LABEL=RUN_DIR"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).parent / "data" / "ten_documents.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)
    runs = {}
    for item in args.run:
        if "=" not in item:
            parser.error("run must be LABEL=RUN_DIR")
        label, directory = item.split("=", 1)
        if not label or any(
            character
            not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for character in label
        ):
            parser.error("Run labels may contain only letters, digits, _ and -")
        if label in runs:
            parser.error("Run labels must be unique")
        runs[label] = Path(directory)
    args.runs = runs
    return args


def main(argv=None):
    import json

    args = parse_args(argv)
    data = load_case_data(args.data)
    documents = data["documents"]
    doc_ids = [document["id"] for document in documents]
    if len(doc_ids) < 2:
        raise ValueError("Router task permutation requires at least two documents")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.output_dir}")
    configs = {
        label: json.loads((directory / "config.json").read_text())
        for label, directory in args.runs.items()
    }
    expected_sha = dataset_sha256(args.data)
    for label, config in configs.items():
        if config["methods"] != ["poly2cr"] or config["dataset_sha256"] != expected_sha:
            raise ValueError(f"{label}: expected a Poly2cr run of the same fixture")
        if (
            config["model"] != args.model
            and Path(config["model"]).resolve() != Path(args.model).resolve()
        ):
            raise ValueError(f"{label}: model path differs from the recorded run")
        if config.get("resolved_dtype", config["dtype"]) != args.dtype:
            raise ValueError(f"{label}: dtype differs from the recorded run")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=args.local_files_only
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=getattr(torch, args.dtype),
        local_files_only=args.local_files_only,
        attn_implementation="eager",
    ).to(args.device)
    base.requires_grad_(False)
    metadata = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "device": args.device,
        "dtype": args.dtype,
        "dataset_sha256": expected_sha,
        "scope": "Post-training checkpoint gradient and inference-only router ablation diagnostics; zero optimizer steps",
        "task_permutation": {
            doc: doc_ids[(index + 1) % len(doc_ids)]
            for index, doc in enumerate(doc_ids)
        },
        "versions": {
            name: importlib.metadata.version(name) for name in ("torch", "transformers")
        },
        "source_sha256": {
            name: file_sha256(Path(__file__).parent / name)
            for name in (
                "probe_router.py",
                "case_study.py",
                "common_residual.py",
                "data.py",
            )
        },
        "runs": {
            label: {
                "directory": str(directory),
                "checkpoint_sha256": file_sha256(directory / "poly2cr" / "adapter.pt"),
            }
            for label, directory in args.runs.items()
        },
    }
    write_json(args.output_dir / "config.json", metadata)
    summary = {}
    for label, directory in args.runs.items():
        checkpoint_path = directory / "poly2cr" / "adapter.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config = configs[label]
        if (
            checkpoint["method"] != "poly2cr"
            or checkpoint["doc_ids"] != doc_ids
            or checkpoint["rank"] != config["rank"]
            or checkpoint["alpha"] != config["alpha"]
        ):
            raise ValueError(f"{label}: checkpoint method/tasks/rank/alpha differ")
        del checkpoint
        destination = args.output_dir / label
        destination.mkdir()
        model = restore_adapter_checkpoint(
            base, checkpoint_path, expected_dataset_sha256=expected_sha
        )
        initial_state = adapter_state(model)
        snapshot = router_snapshot(model, doc_ids)
        current = {
            "scope": "Original checkpoint, then inference-only uniform/cyclic-permuted routing conditions",
            "effective_router_learning_rate": config["poly2cr_optimizer_groups"][
                "router_lr"
            ],
        }
        try:
            write_json(
                destination / "factor_perturbations.json",
                factor_perturbations(model, doc_ids),
            )
            current["gradient_probe"] = gradient_probe(
                model, tokenizer, documents, config, args.device
            )
            write_json(destination / "gradient_probe.json", current["gradient_probe"])
            evaluation_args = SimpleNamespace(
                prompt_format=config["prompt_format"],
                max_length=config["max_length"],
                max_new_tokens=config["max_new_tokens"],
                gradient_checkpointing=config["gradient_checkpointing"],
            )
            saved = json.loads((directory / "poly2cr" / "predictions.json").read_text())
            learned = None
            for condition in ("learned", "uniform", "cyclic_permuted"):
                set_router_condition(model, snapshot, condition, len(doc_ids))
                predictions = evaluate(
                    model, tokenizer, documents, "poly2cr", evaluation_args, args.device
                )
                write_json(destination / f"{condition}_predictions.json", predictions)
                if condition == "learned":
                    learned = predictions
                    current["restored_vs_saved"] = compare_predictions(
                        predictions, saved
                    )
                current[condition] = {
                    **summarize_predictions(predictions),
                    "comparison_vs_learned": compare_predictions(predictions, learned),
                }
                print(
                    {
                        "run": label,
                        "condition": condition,
                        **current[condition]["overall"],
                    },
                    flush=True,
                )
        finally:
            try:
                set_router_condition(model, snapshot, "learned", len(doc_ids))
                model.zero_grad(set_to_none=True)
                actual = {
                    name: parameter
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad
                }
                unchanged = set(actual) == set(initial_state) and all(
                    torch.equal(actual[name].detach().cpu(), value)
                    for name, value in initial_state.items()
                )
                current["adaptation_tensors_restored_exactly"] = unchanged
                if not unchanged:
                    raise RuntimeError(
                        "Router probe unexpectedly changed adaptation weights"
                    )
            finally:
                clear_routing_cache(model)
                model.clear_experts()
                del model, initial_state, snapshot
                gc.collect()
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()
        summary[label] = current
        write_json(destination / "summary.json", current)
        write_json(args.output_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
