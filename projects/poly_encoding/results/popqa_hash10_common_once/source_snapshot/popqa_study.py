"""Compare grouped common/residual Poly using the official P-RAG PopQA protocol.

The official repository remains an external dependency. Its tokenizer prompts,
training sequences, padding/truncation and answer scoring are called directly.
"""

import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace


MODEL_ALIAS = "qwen2.5-1.5b-instruct"


def pin_float32_precision():
    """Undo MTTL's import-time TF32 policy to match the official FP32 run."""
    import torch

    torch.set_float32_matmul_precision("highest")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def peft_reference_factors(model, adapter_path):
    """Read PEFT's A/B orientation into MTTL's input-by-rank convention."""
    from safetensors.torch import load_file

    state = load_file(str(Path(adapter_path) / "adapter_model.safetensors"))
    result = {}
    used = set()
    for container in model.experts_containers:
        name = container.layer_name
        factors = {}
        for output_key, peft_key in (("a", "lora_A"), ("b", "lora_B")):
            suffix = f"{name}.{peft_key}.weight"
            matches = [key for key in state if key.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f"Expected one PEFT tensor ending in {suffix}: {matches}")
            key = matches[0]
            used.add(key)
            factors[output_key] = state[key].T.contiguous().float()
        result[name] = factors
    if used != set(state):
        raise ValueError("Initial PEFT checkpoint contains unexpected adaptation tensors")
    return result


def build_popqa_poly(base, doc_ids, init_adapter, *, seed=42, rank=2, alpha=32):
    import torch
    from .case_study import build_adapter_model
    from .common_residual import convert_to_common_residual

    pin_float32_precision()
    torch.manual_seed(seed)
    model = build_adapter_model(base, "poly2", doc_ids, rank, alpha)
    pin_float32_precision()
    reference = peft_reference_factors(model, init_adapter)
    initialization = convert_to_common_residual(
        model, reference, residual_scale=1.0, seed=seed
    )
    model = model.to(next(base.parameters()).device)
    return model, initialization


def protocol_config(args, modules, data_path, manifest):
    source_paths = [
        "popqa_study.py", "popqa_data.py", "case_study.py",
        "common_residual.py", "alignment.py", "retrieved_poly.py",
    ]
    return {
        "model": str(args.model.resolve()),
        "model_alias": MODEL_ALIAS,
        "dataset_sha256": file_hash(data_path),
        "questions": manifest["questions"],
        "sample": args.sample,
        "epochs": args.epochs,
        "group_size": args.group_size,
        "grouping": "sort by passage SHA256, augmentation SHA256, occurrence ID; consecutive banks",
        "rank": 2,
        "alpha": 32,
        "dropout": 0,
        "lr": args.lr,
        "residual_lr": args.lr,
        "router_lr": args.router_lr,
        "adamw": {"betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01},
        "gradient_clipping": None,
        "dtype": "float32",
        "float32_matmul_precision": "highest",
        "batch_size": 1,
        "shuffle": False,
        "seed": args.seed,
        "max_length": 3000,
        "max_new_tokens": 20,
        "initial_adapter_sha256": file_hash(args.init_adapter / "adapter_model.safetensors"),
        "official_source_sha256": modules.source_sha256,
        "source_sha256": {
            name: file_hash(Path(__file__).parent / name) for name in source_paths
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "peft", "numpy", "accelerate")
        },
    }


def train_banks(args, modules, data, groups, config, fingerprint):
    import numpy as np
    import torch
    from .case_study import adapter_state
    from .common_residual import parameter_groups

    pin_float32_precision()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    base, tokenizer, _ = modules.utils.get_model(MODEL_ALIAS)
    base.requires_grad_(False)
    log_path = args.output_dir / "training.jsonl"
    for bank_index, documents in enumerate(groups):
        if args.limit_groups is not None and bank_index >= args.limit_groups:
            break
        bank_id = f"bank_{bank_index:03d}"
        directory = args.output_dir / "banks" / bank_id
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint_path = directory / "adapter.pt"
        if checkpoint_path.exists():
            saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if saved.get("protocol_sha256") != fingerprint:
                raise ValueError(f"Saved bank has a different protocol: {bank_id}")
            print(json.dumps({"event": "skip_complete", "bank": bank_id}), flush=True)
            continue
        started = time.monotonic()
        doc_ids = [document["doc_id"] for document in documents]
        model, initialization = build_popqa_poly(
            base, doc_ids, args.init_adapter, seed=args.seed
        )
        parameters = parameter_groups(model)
        optimizer = torch.optim.AdamW(
            [
                {"params": parameters["common"], "lr": args.lr},
                {"params": parameters["residual"], "lr": args.lr},
                {"params": parameters["router"], "lr": args.router_lr},
            ],
            lr=args.lr,
        )
        tokenized = []
        for document in documents:
            augment = {
                "passage": document["passage"],
                f"{MODEL_ALIAS}_rewrite": document["rewrite"],
                f"{MODEL_ALIAS}_qa": document["qa"],
            }
            ids = modules.encode.get_train_data(
                MODEL_ALIAS, [augment], tokenizer, SimpleNamespace(with_cot=False)
            )
            dataset = modules.encode.TrainingData(ids, tokenizer, max_length=3000)
            tokenized.extend((document["doc_id"], row) for row in dataset)
        model.train()
        collator = modules.encode.TrainingDataCollator(tokenizer, base.device)
        losses = []
        for epoch in range(args.epochs):
            epoch_losses = []
            for doc_id, row in tokenized:
                batch = collator([row])
                optimizer.zero_grad()
                loss = model(**batch, task_names=[doc_id]).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss in {bank_id}/{doc_id}")
                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())
            losses.append(sum(epoch_losses) / len(epoch_losses))
        state = adapter_state(model)
        checkpoint = {
            "method": "poly2cr", "rank": 2, "alpha": 32.0,
            "doc_ids": doc_ids, "state_dict": state,
            "dataset_sha256": config["dataset_sha256"],
            "model": config["model"], "poly_residual_scale": 1.0,
            "initialization_seed": args.seed, "protocol_sha256": fingerprint,
        }
        temporary = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(checkpoint_path)
        record = {
            "bank": bank_id, "documents": doc_ids, "epochs": args.epochs,
            "rows_per_epoch": len(tokenized),
            "nonpadding_tokens_per_epoch": sum(sum(row["attention_mask"]) for _, row in tokenized),
            "padded_tokens_per_epoch": len(tokenized) * 3000,
            "optimizer_steps": len(tokenized) * args.epochs,
            "mean_epoch_losses": losses,
            "trainable_parameters": sum(value.numel() for value in state.values()),
            "checkpoint_bytes": checkpoint_path.stat().st_size,
            "elapsed_seconds": time.monotonic() - started,
        }
        write_json(directory / "metrics.json", record)
        write_json(directory / "initialization.json", initialization)
        with log_path.open("a") as log:
            log.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        model.clear_experts()
        del model, optimizer, parameters, state, checkpoint, tokenized
        torch.cuda.empty_cache()
        gc.collect()
    del base
    gc.collect()
    torch.cuda.empty_cache()


def evaluate_banks(args, modules, data, groups, config, fingerprint):
    import torch
    from .case_study import restore_adapter_checkpoint
    from .common_residual import CommonResidualLoRAContainer
    from .retrieved_poly import capture_common_residual_bank, retrieved_common_residual

    pin_float32_precision()
    base, tokenizer, generation_config = modules.utils.get_model(MODEL_ALIAS, max_new_tokens=20)
    base.requires_grad_(False)
    banks = {}
    doc_bank = {}
    parameter_count = checkpoint_bytes = 0
    for bank_index, documents in enumerate(groups):
        bank_id = f"bank_{bank_index:03d}"
        directory = args.output_dir / "banks" / bank_id
        path = directory / "adapter.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("protocol_sha256") != fingerprint:
            raise ValueError(f"Checkpoint protocol mismatch: {bank_id}")
        parameter_count += sum(value.numel() for value in checkpoint["state_dict"].values())
        checkpoint_bytes += path.stat().st_size
        model = restore_adapter_checkpoint(base, path, config["dataset_sha256"]).eval()
        pin_float32_precision()
        banks[bank_id] = capture_common_residual_bank(model)
        doc_bank.update({document["doc_id"]: bank_id for document in documents})
        if bank_index != len(groups) - 1:
            model.clear_experts()
            del model
    model.eval()
    for method in args.inference_methods:
        started = time.monotonic()
        predictions = []
        for index, row in enumerate(data):
            retrieval = [
                (doc_bank[f"q{index:04d}_p{pid}"], f"q{index:04d}_p{pid}")
                for pid in range(len(row["passages"]))
            ]
            with retrieved_common_residual(model, banks, retrieval):
                text = modules.utils.predict(
                    model, tokenizer, generation_config, row["question"],
                    with_cot=False,
                    passages=row["passages"] if method == "combine" else None,
                )
            prediction = {
                "test_id": index, "question": row["question"],
                "answer": row["answer"], "text": text,
                "retrieval": retrieval,
                **modules.utils.evaluate(text, row["answer"], False),
            }
            predictions.append(prediction)
            if (index + 1) % 25 == 0:
                print(json.dumps({"event": "evaluate", "method": method, "questions": index + 1}), flush=True)
            write_json(args.output_dir / f"{method}_predictions.json", predictions)
        summary = {
            metric: sum(float(prediction[metric]) for prediction in predictions) / len(predictions)
            for metric in ("em", "f1", "prec", "recall")
        }
        summary.update({
            "n": len(predictions), "method": method,
            "bank_count": len(banks), "trainable_parameters": parameter_count,
            "checkpoint_bytes": checkpoint_bytes,
            "elapsed_seconds": time.monotonic() - started,
            "protocol_sha256": fingerprint,
        })
        write_json(args.output_dir / f"{method}_metrics.json", summary)
        print(json.dumps(summary), flush=True)
    model.clear_experts()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--init-adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--sample", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--router-lr", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-groups", type=int)
    parser.add_argument("--inference-methods", nargs="+", choices=("prag", "combine"), default=["prag"])
    args = parser.parse_args(argv)
    if min(args.sample, args.epochs, args.group_size) < 1 or min(args.lr, args.router_lr) <= 0:
        parser.error("Counts and learning rates must be positive")
    return args


def main(argv=None):
    from .popqa_data import (
        dataset_manifest, document_occurrences, group_occurrences,
        load_official_modules, load_popqa,
    )

    args = parse_args(argv)
    data_path = args.official_root / "data_aug" / "popqa" / MODEL_ALIAS / "total.json"
    data = load_popqa(data_path, sample=args.sample)
    documents = document_occurrences(data)
    groups = group_occurrences(documents, args.group_size)
    manifest = dataset_manifest(data_path, data, group_size=args.group_size)
    modules = load_official_modules(args.official_root)
    modules.utils.get_model_path = lambda name: str(args.model.resolve()) if name == MODEL_ALIAS else name
    # Use the actual selected question count regardless of manifest key names.
    manifest["questions"] = len(data)
    config = protocol_config(args, modules, data_path, manifest)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output directory contains a different training protocol")
    write_json(config_path, config)
    write_json(args.output_dir / "dataset_manifest.json", manifest)
    if args.phase in ("train", "all"):
        train_banks(args, modules, data, groups, config, fingerprint)
    if args.phase in ("evaluate", "all"):
        evaluate_banks(args, modules, data, groups, config, fingerprint)


if __name__ == "__main__":
    main()
