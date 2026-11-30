"""Diagnose Poly/shared equivalence without training another model.

The Poly controls copy a trained shared adapter into every skill. Their scores
measure representation/forward equivalence, not independently trained Poly QA.
"""

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
from pathlib import Path
from types import SimpleNamespace

from .case_study import (
    build_adapter_model,
    evaluate,
    generation_prompt,
    restore_adapter_checkpoint,
    write_json,
)
from .data import dataset_sha256, load_case_data, summarize_predictions


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def containers_by_layer(model):
    return {container.layer_name: container for container in model.experts_containers}


def copy_factors(model):
    """CPU copies indexed by layer; names such as shared/e0 are excluded."""
    factors = {}
    for layer, container in containers_by_layer(model).items():
        expert = container.expert_names[0]
        factors[layer] = (
            container.lora_a[expert].detach().float().cpu().clone(),
            container.lora_b[expert].detach().float().cpu().clone(),
        )
    return factors


def tensor_map_sha256(factors):
    digest = hashlib.sha256()
    for layer, (a, _) in sorted(factors.items()):
        digest.update(layer.encode("utf-8"))
        digest.update(a.contiguous().numpy().tobytes())
    return digest.hexdigest()


def initialization_audit(base, doc_ids, rank, alpha, device, seed):
    """Compare actual default effective A initialization under uniform-ish gates."""
    import torch

    results = {}
    shared_factors = None
    for method in ("shared", "poly1", "poly2", "poly3"):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = build_adapter_model(base, method, doc_ids, rank, alpha).to(device)
        first_factors = copy_factors(model)
        if shared_factors is None:
            shared_factors = first_factors
        first_sq = effective_sq = 0.0
        count = 0
        zero_b = True
        per_layer = {}
        matching = 0
        for layer, container in containers_by_layer(model).items():
            bank = torch.stack(
                [
                    container.lora_a[name].detach().float().cpu()
                    for name in container.expert_names
                ]
            )
            if method == "shared":
                weights = torch.ones(1)
            else:
                weights = (
                    container.selector._get_weights(task_names=[doc_ids[0]])[0, 0]
                    .detach()
                    .float()
                    .cpu()
                )
            effective = torch.einsum("e,eir->ir", weights, bank)
            first = bank[0]
            first_ss = first.double().square().sum().item()
            effective_ss = effective.double().square().sum().item()
            first_sq += first_ss
            effective_sq += effective_ss
            count += first.numel()
            same = torch.equal(first, shared_factors[layer][0])
            matching += int(same)
            zero_b = zero_b and all(
                torch.count_nonzero(container.lora_b[name]).item() == 0
                for name in container.expert_names
            )
            per_layer[layer] = {
                "first_A_matches_shared": same,
                "first_A_rms": (first_ss / first.numel()) ** 0.5,
                "effective_A_rms": (effective_ss / first.numel()) ** 0.5,
                "effective_to_first_A_rms": (effective_ss / first_ss) ** 0.5,
                "first_document_routing_weights": weights.tolist(),
            }
        results[method] = {
            "layers": len(first_factors),
            "first_skill_A_sha256": tensor_map_sha256(first_factors),
            "first_skill_A_layers_matching_shared": matching,
            "all_B_zero": zero_b,
            "first_A_rms": (first_sq / count) ** 0.5,
            "effective_A_rms": (effective_sq / count) ** 0.5,
            "effective_to_first_A_rms": (effective_sq / first_sq) ** 0.5,
            "per_layer": per_layer,
        }
        model.clear_experts()
        del model
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return {
        "seed": seed,
        "note": "Each method resets CPU/CUDA seeds before constructing adapters. Effective A uses the first known document's default routing weights. Different effective initialization is not by itself proof of the cause of QA degradation.",
        "methods": results,
    }


def probe_logits(model, tokenizer, documents, device):
    """Last-token logits at three fixed QA prompts, before any answer generation."""
    import torch

    indices = sorted({0, len(documents) // 2, len(documents) - 1})
    outputs = {}
    model.eval()
    with torch.inference_mode():
        for index in indices:
            document = documents[index]
            qa = document["eval_qa"][0]
            prompt = generation_prompt(tokenizer, qa["question"], prompt_format="chat")
            inputs = tokenizer(
                prompt, return_tensors="pt", add_special_tokens=False
            ).to(device)
            logits = model(
                **inputs, task_names=[document["id"]], use_cache=False
            ).logits
            outputs[qa["id"]] = logits[0, -1].detach().float().cpu()
    return outputs


def embed_shared(model, factors):
    """Every skill gets identical A/B, with exactly uniform frozen gate logits."""
    import torch

    containers = containers_by_layer(model)
    if set(containers) != set(factors):
        raise ValueError("Shared and Poly target layers differ")
    with torch.no_grad():
        for layer, container in containers.items():
            a, b = factors[layer]
            for expert in container.expert_names:
                container.lora_a[expert].copy_(a)
                container.lora_b[expert].copy_(b)
        for name, parameter in model.named_parameters():
            if "module_logits" in name.split("."):
                parameter.zero_()
                parameter.requires_grad_(False)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--shared-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).parent / "data" / "ten_documents.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    data = load_case_data(args.data)
    documents = data["documents"]
    doc_ids = [document["id"] for document in documents]
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    checkpoint = torch.load(
        args.shared_checkpoint, map_location="cpu", weights_only=True
    )
    if checkpoint["method"] != "shared":
        raise ValueError("--shared-checkpoint must contain a shared adapter")
    if checkpoint["doc_ids"] != doc_ids:
        raise ValueError("Checkpoint and fixture document IDs/order differ")
    if checkpoint["dataset_sha256"] != dataset_sha256(args.data):
        raise ValueError("Checkpoint and fixture SHA256 differ")
    del checkpoint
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
    metadata = torch.load(args.shared_checkpoint, map_location="cpu", weights_only=True)
    rank, alpha = metadata["rank"], metadata["alpha"]
    del metadata
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "study_type": "representation and initialization diagnostic; no independently trained Poly scores",
            "dataset_sha256": dataset_sha256(args.data),
            "shared_checkpoint_sha256": file_sha256(args.shared_checkpoint),
            "rank": rank,
            "alpha": alpha,
            "versions": {
                package: importlib.metadata.version(package)
                for package in ("torch", "transformers")
            },
            "source_sha256": {
                name: file_sha256(Path(__file__).parent / name)
                for name in ("audit_poly.py", "case_study.py", "data.py")
            },
        }
    )
    write_json(args.output_dir / "config.json", config)
    initialization = initialization_audit(
        base, doc_ids, rank, alpha, args.device, args.seed
    )
    write_json(args.output_dir / "initialization.json", initialization)
    print(
        {
            method: {key: value for key, value in result.items() if key != "per_layer"}
            for method, result in initialization["methods"].items()
        },
        flush=True,
    )

    eval_args = SimpleNamespace(
        prompt_format="chat",
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        gradient_checkpointing=False,
    )
    shared = restore_adapter_checkpoint(
        base, args.shared_checkpoint, expected_dataset_sha256=dataset_sha256(args.data)
    )
    shared.eval()
    learned_factors = copy_factors(shared)
    reference_logits = probe_logits(shared, tokenizer, documents, args.device)
    reference_predictions = evaluate(
        shared, tokenizer, documents, "shared", eval_args, args.device
    )
    write_json(args.output_dir / "shared_predictions.json", reference_predictions)
    summary = {
        "shared": {
            **summarize_predictions(reference_predictions),
            "control": "restored independently trained shared checkpoint",
        }
    }
    shared.clear_experts()
    del shared
    for method in ("poly1", "poly2", "poly3"):
        print(
            f"Evaluating {method} with every skill copied from the trained shared adapter",
            flush=True,
        )
        model = build_adapter_model(base, method, doc_ids, rank, alpha).to(args.device)
        embed_shared(model, learned_factors)
        logits = probe_logits(model, tokenizer, documents, args.device)
        predictions = evaluate(
            model, tokenizer, documents, method, eval_args, args.device
        )
        mismatches = [
            candidate["question_id"]
            for candidate, reference in zip(predictions, reference_predictions)
            if candidate["question_id"] != reference["question_id"]
            or candidate["prediction"] != reference["prediction"]
        ]
        differences = {
            question_id: {
                "max_abs": (value - reference_logits[question_id]).abs().max().item(),
                "rms": (value - reference_logits[question_id])
                .square()
                .mean()
                .sqrt()
                .item(),
            }
            for question_id, value in logits.items()
        }
        summary[method] = {
            **summarize_predictions(predictions),
            "control": "trained shared factors replicated into all skills, uniform frozen gates; no Poly training",
            "prediction_mismatches_vs_shared": len(mismatches),
            "mismatched_question_ids": mismatches,
            "last_token_logit_differences_vs_shared": differences,
        }
        write_json(
            args.output_dir / f"{method}_embedded_shared_predictions.json", predictions
        )
        write_json(args.output_dir / "summary.json", summary)
        print(
            {
                "method": method,
                **summary[method]["overall"],
                "mismatches": len(mismatches),
                "logit_differences": differences,
            },
            flush=True,
        )
        model.clear_experts()
        del model
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    write_json(args.output_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
