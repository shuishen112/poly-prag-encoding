"""Compare independent document LoRAs with existing MTTL Poly routing.

Run from the repository root: python -m projects.poly_encoding.case_study --help
All heavy imports are deferred so --validate-only needs only Python's stdlib.
"""

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import subprocess
import time

from .data import (
    dataset_sha256,
    load_case_data,
    qa_prompt,
    score_answer,
    summarize_predictions,
    training_rows,
)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def build_adapter_model(
    base_model,
    method,
    doc_ids,
    rank=2,
    alpha=32.0,
    *,
    residual_scale=1.0,
    initialization_seed=42,
):
    """Wrap an unmodified HF causal LM; call result.clear_experts() before reusing it."""
    from mttl.models.containers.base import ExpertContainer
    from mttl.models.containers.selectors.base import (
        DefaultExpertSelectorConfig,
        TaskNameSelectorConfig,
    )
    from mttl.models.containers.selectors.poly_selector import PolySelectorConfig
    from mttl.models.expert_model import (
        MoEModel,
        MoEModelConfig,
        MultiExpertModel,
        MultiExpertModelConfig,
    )
    from mttl.models.modifiers.lora import LoRAConfig

    if any(isinstance(module, ExpertContainer) for module in base_model.modules()):
        raise ValueError(
            "Base model already contains adapters; call clear_experts() first"
        )
    if len(set(doc_ids)) != len(doc_ids) or not doc_ids:
        raise ValueError("doc_ids must be nonempty and unique")
    if method == "poly2cr":
        from .alignment import capture_reference_factors
        from .common_residual import convert_to_common_residual, parameter_groups

        reference_model = build_adapter_model(
            base_model, "shared", doc_ids, rank, alpha
        )
        reference = capture_reference_factors(reference_model)
        reference_model.clear_experts()
        model = build_adapter_model(base_model, "poly2", doc_ids, rank, alpha)
        diagnostics = convert_to_common_residual(
            model, reference, residual_scale=residual_scale, seed=initialization_seed
        )
        model._common_residual_initialization = diagnostics
        parameter_groups(model)  # Validate disjoint, exhaustive trainable groups.
        return model
    base_model.requires_grad_(False)
    modifier = LoRAConfig(
        lora_rank=rank,
        lora_alpha=alpha,
        lora_dropout=0,
        modify_modules=r".*\.mlp",
        modify_layers="gate_proj|up_proj|down_proj",
    )
    if method == "lora":
        model = MultiExpertModel(
            MultiExpertModelConfig(
                selector_config=TaskNameSelectorConfig(selector_logging=False)
            ),
            model_object=base_model,
        )
        for doc_id in doc_ids:
            model.add_empty_expert(doc_id, modifier)
    elif method == "shared":
        model = MultiExpertModel(
            MultiExpertModelConfig(
                selector_config=DefaultExpertSelectorConfig(selector_logging=False)
            ),
            model_object=base_model,
        )
        model.add_empty_expert("shared", modifier, is_default=True)
    elif method in ("poly1", "poly2", "poly3"):
        model = MoEModel(
            MoEModelConfig(
                moe_num_experts=int(method[-1]),
                modifier_config=modifier,
                selector_config=PolySelectorConfig(
                    task_names=list(doc_ids),
                    n_splits=1,
                    allow_unknown_tasks=False,
                    lora_merge_after=False,
                    selector_logging=False,
                ),
            ),
            model_object=base_model,
        )
    else:
        raise ValueError(f"Unknown adapter method: {method}")
    count = 0
    for name, parameter in model.named_parameters():
        trainable = any(
            part in name.split(".") for part in ("lora_a", "lora_b", "module_logits")
        )
        parameter.requires_grad_(trainable)
        count += parameter.numel() if trainable else 0
    if count == 0:
        raise ValueError(
            "No adapters matched: this example requires Qwen2/Llama-style FFN gate_proj/up_proj/down_proj"
        )
    return model


def adapter_state(model):
    """Only adaptation tensors; frozen backbone weights are deliberately excluded."""
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def restore_adapter_checkpoint(base_model, path, expected_dataset_sha256=None):
    """Restore an adapter-only checkpoint onto the same unmodified base checkpoint.

    The caller is responsible for loading the exact base model recorded in ``model``.
    A dataset hash can additionally protect against an accidental task-ID mismatch.
    """
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        expected_dataset_sha256 is not None
        and checkpoint["dataset_sha256"] != expected_dataset_sha256
    ):
        raise ValueError("Adapter checkpoint dataset SHA256 does not match")
    model = build_adapter_model(
        base_model,
        checkpoint["method"],
        checkpoint["doc_ids"],
        checkpoint["rank"],
        checkpoint["alpha"],
        residual_scale=checkpoint.get("poly_residual_scale", 1.0),
        initialization_seed=checkpoint.get("initialization_seed", 42),
    )
    parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    state = checkpoint["state_dict"]
    if set(parameters) != set(state):
        model.clear_experts()
        raise ValueError(
            "Adapter checkpoint tensor names do not match reconstructed model"
        )
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(state[name])
    # PolySelector.on_add_expert creates its router tensor on CPU, even when the
    # supplied backbone already lives on a GPU. Keep the reconstructed bank and
    # router on the same device as that backbone before the first forward pass.
    return model.to(next(base_model.parameters()).device)


def routing_weights(model, method, doc_ids):
    if method == "lora":
        return {
            "type": "oracle_document_selection",
            "documents": {d: {d: 1.0} for d in doc_ids},
        }
    if method == "shared":
        return {
            "type": "fixed_shared_adapter",
            "documents": {d: {"shared": 1.0} for d in doc_ids},
        }
    selectors = {}
    for family, selector_list in model.selectors.items():
        for index, selector in enumerate(selector_list):
            selectors[f"{family}:{index}:{selector.layer_name}"] = {
                doc_id: selector.get_routing_weights(task_name=doc_id)
                for doc_id in doc_ids
            }
    return {"type": "oracle_document_conditioned_poly", "selectors": selectors}


def tokenize_training(tokenizer, rows, max_length, prompt_format="chat"):
    """Fail on truncation rather than silently dropping a document's answers."""
    encoded = []
    for row in rows:
        is_chat = prompt_format == "chat" and "messages" in row
        if is_chat:
            if not tokenizer.chat_template:
                raise ValueError(
                    "--prompt-format chat requires a tokenizer with a chat template"
                )
            ids = tokenizer.apply_chat_template(
                row["messages"], tokenize=True, add_generation_prompt=False
            )
        else:
            ids = tokenizer(row["text"], add_special_tokens=True)["input_ids"]
        if (
            not is_chat
            and tokenizer.eos_token_id is not None
            and (not ids or ids[-1] != tokenizer.eos_token_id)
        ):
            ids.append(tokenizer.eos_token_id)
        if len(ids) > max_length:
            raise ValueError(
                f"Training sequence for {row['doc_id']} has {len(ids)} tokens, exceeds --max-length={max_length}"
            )
        encoded.append({**row, "input_ids": ids})
    return encoded


def generation_prompt(tokenizer, question, context=None, prompt_format="chat"):
    """Match QA training serialization and begin a fresh assistant turn at inference."""
    prompt = qa_prompt(question, context)
    if prompt_format == "chat":
        if not tokenizer.chat_template:
            raise ValueError(
                "--prompt-format chat requires a tokenizer with a chat template"
            )
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt.removesuffix("\nAnswer:")}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def build_common_residual_optimizer(model, args):
    """Use shared's Adam settings for common tensors, independent parameter states."""
    import torch
    from .common_residual import parameter_groups

    groups = parameter_groups(model)
    residual_lr = getattr(args, "residual_lr", None)
    router_lr = getattr(args, "router_lr", None)
    freeze = getattr(args, "freeze_specialization", False)
    rates = {
        "common": args.lr,
        "residual": 0.0
        if freeze
        else (args.lr if residual_lr is None else residual_lr),
        "router": 0.0 if freeze else (args.lr if router_lr is None else router_lr),
    }
    optimizer = torch.optim.AdamW(
        [
            {"params": parameters, "lr": rates[name], "name": name}
            for name, parameters in groups.items()
            if parameters
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )
    return optimizer, groups


def clip_common_residual_gradients(groups, max_norm=1.0):
    """Residual/router gradients never enter the common block's clipping norm."""
    import torch

    common = torch.nn.utils.clip_grad_norm_(groups["common"], max_norm)
    specialization = torch.nn.utils.clip_grad_norm_(
        groups["residual"] + groups["router"], max_norm
    )
    return {
        "common_grad_norm_before_clip": float(common),
        "specialization_grad_norm_before_clip": float(specialization),
    }


def train(model, encoded_rows, args, device):
    import torch

    from .common_residual import is_common_residual_model

    coordinate_groups = None
    if is_common_residual_model(model):
        optimizer, coordinate_groups = build_common_residual_optimizer(model, args)
    else:
        adapter_parameters, router_parameters = [], []
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                (
                    router_parameters
                    if "module_logits" in name.split(".")
                    else adapter_parameters
                ).append(parameter)
        groups = [{"params": adapter_parameters, "lr": args.lr}]
        if router_parameters:
            groups.append(
                {"params": router_parameters, "lr": args.router_lr or args.lr}
            )
        optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    generator = random.Random(args.seed)
    log = []
    model.train()
    for epoch in range(args.epochs):
        indices = list(range(len(encoded_rows)))
        generator.shuffle(indices)
        loss_sum = 0.0
        norm_sums = {
            "common_grad_norm_before_clip": 0.0,
            "specialization_grad_norm_before_clip": 0.0,
        }
        for index in indices:
            row = encoded_rows[index]
            ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=device)
            # set_to_none prevents Adam momentum from updating inactive document LoRAs.
            optimizer.zero_grad(set_to_none=True)
            output = model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                labels=ids.clone(),
                task_names=[row["doc_id"]],
                use_cache=False,
            )
            loss = output.loss
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Nonfinite training loss at epoch {epoch + 1}, document {row['doc_id']}"
                )
            loss.backward()
            if coordinate_groups is None:
                torch.nn.utils.clip_grad_norm_(
                    adapter_parameters + router_parameters, 1.0
                )
            else:
                norms = clip_common_residual_gradients(coordinate_groups, 1.0)
                for name, value in norms.items():
                    norm_sums[name] += value
            optimizer.step()
            loss_sum += loss.detach().float().item()
        item = {
            "epoch": epoch + 1,
            "mean_full_sequence_loss": loss_sum / len(indices),
            "optimizer_steps": (epoch + 1) * len(indices),
        }
        if coordinate_groups is not None:
            item.update(
                {name: value / len(indices) for name, value in norm_sums.items()}
            )
        log.append(item)
        print(json.dumps(item), flush=True)
    del optimizer
    return log


def evaluate(model, tokenizer, documents, method, args, device):
    import torch

    model.eval()
    predictions = []
    with torch.inference_mode():
        for document in documents:
            for qa in document["eval_qa"]:
                prompt = generation_prompt(
                    tokenizer,
                    qa["question"],
                    document["text"] if method == "context" else None,
                    prompt_format=args.prompt_format,
                )
                inputs = tokenizer(
                    prompt,
                    return_tensors="pt",
                    add_special_tokens=args.prompt_format == "plain",
                ).to(device)
                if (
                    inputs["input_ids"].shape[-1] + args.max_new_tokens
                    > args.max_length
                ):
                    raise ValueError(
                        f"Evaluation prompt plus generation for {qa['id']} exceeds --max-length"
                    )
                kwargs = (
                    {"task_names": [document["id"]]}
                    if method not in ("base", "context")
                    else {}
                )
                output = model.generate(
                    **inputs,
                    **kwargs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=not args.gradient_checkpointing,
                )
                prediction = tokenizer.decode(
                    output[0, inputs["input_ids"].shape[-1] :], skip_special_tokens=True
                ).strip()
                predictions.append(
                    {
                        "doc_id": document["id"],
                        "question_id": qa["id"],
                        "kind": qa["kind"],
                        "question": qa["question"],
                        "answers": qa["answers"],
                        "prediction": prediction,
                        **score_answer(prediction, qa["answers"]),
                    }
                )
    return predictions


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).parent / "data" / "ten_documents.json",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[
            "base",
            "context",
            "lora",
            "poly1",
            "poly2",
            "poly3",
            "shared",
            "poly2cr",
        ],
        default=["base", "context", "lora", "shared", "poly1", "poly2", "poly3"],
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--router-lr", type=float)
    parser.add_argument("--residual-lr", type=float)
    parser.add_argument(
        "--freeze-specialization",
        action="store_true",
        help="Poly2cr sanity control: residual/router learning rates are zero; common remains trainable",
    )
    parser.add_argument(
        "--poly-init",
        choices=["independent", "shared-centered"],
        default="independent",
        help="Original independent skills, or a cold shared reference plus mean-zero skill residuals",
    )
    parser.add_argument(
        "--poly-residual-scale",
        type=float,
        default=1.0,
        help="Residual A RMS relative to shared A RMS for shared-centered initialization",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--prompt-format",
        choices=["chat", "plain"],
        default="chat",
        help="Use the checkpoint's chat template for QA train/eval; rewrites remain plain LM text",
    )
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    if (
        args.epochs < 1
        or args.rank < 1
        or args.alpha <= 0
        or args.lr <= 0
        or (args.router_lr is not None and args.router_lr <= 0)
        or (args.residual_lr is not None and args.residual_lr <= 0)
    ):
        parser.error("epochs, rank, alpha, and learning rates must be positive")
    if args.max_new_tokens < 1 or args.max_length <= args.max_new_tokens:
        parser.error("max-length must exceed positive max-new-tokens")
    if len(set(args.methods)) != len(args.methods):
        parser.error("methods must be unique")
    if args.freeze_specialization and args.methods != ["poly2cr"]:
        parser.error("freeze-specialization requires --methods poly2cr")
    if not math.isfinite(args.poly_residual_scale) or args.poly_residual_scale < 0:
        parser.error("poly-residual-scale must be finite and nonnegative")
    if not args.validate_only and args.output_dir is None:
        parser.error("--output-dir is required unless --validate-only")
    return args


def main(argv=None):
    args = parse_args(argv)
    data = load_case_data(args.data)
    documents = data["documents"]
    rows = training_rows(documents)
    doc_ids = [d["id"] for d in documents]
    validation = {
        "documents": len(documents),
        "training_sequences": len(rows),
        "evaluation_questions": sum(len(d["eval_qa"]) for d in documents),
        "dataset_sha256": dataset_sha256(args.data),
    }
    print(json.dumps(validation), flush=True)
    if args.validate_only:
        return
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_name = args.dtype
    if dtype_name == "auto":
        dtype_name = (
            ("bfloat16" if torch.cuda.is_bf16_supported() else "float32")
            if device.startswith("cuda")
            else "float32"
        )
    if dtype_name == "float16":
        raise ValueError(
            "float16 training needs loss scaling; use bfloat16 or float32 for this minimal runner"
        )
    dtype = getattr(torch, dtype_name)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=args.local_files_only
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
        attn_implementation="eager",
    ).to(device)
    base.requires_grad_(False)
    if args.gradient_checkpointing:
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    encoded = tokenize_training(tokenizer, rows, args.max_length, args.prompt_format)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(validation)
    config.update(
        {
            "resolved_device": device,
            "resolved_dtype": dtype_name,
            "model_commit": getattr(base.config, "_commit_hash", None),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "training_tokens_per_epoch": sum(len(row["input_ids"]) for row in encoded),
            "routing": "lora/poly*: oracle known document ID; shared: fixed single LoRA; no retrieval is evaluated",
            "loss": "full sequence causal LM, including document and question",
            "rewrite_format": "plain Article text with EOS; QA uses the selected prompt format",
            "augmentation": "fixture-provided rewrite and three QA pairs, no API generation",
            "poly_semantics": "normalized sigmoid routing; factor-first A/B mixtures; n_splits=1",
            "poly_initialization_scope": "shared-centered changes only cold initialization, including uniform gates; optimizer and clipping are unchanged, so this is not a matched-trajectory optimizer",
            "common_residual_optimizer": "poly2cr: common AdamW lr=lr, betas=(0.9,0.999), eps=1e-8, weight_decay=0; common norm clipped independently to 1.0, residual+router norm independently to 1.0",
            "resolved_poly_initialization": {
                method: "cold shared reference in common/residual coordinates"
                if method == "poly2cr"
                else args.poly_init
                for method in args.methods
                if method.startswith("poly")
            },
            "poly2cr_optimizer_groups": {
                "common_lr": args.lr,
                "residual_lr": 0.0
                if args.freeze_specialization
                else (args.lr if args.residual_lr is None else args.residual_lr),
                "router_lr": 0.0
                if args.freeze_specialization
                else (args.lr if args.router_lr is None else args.router_lr),
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": 0.0,
                "common_clip_norm": 1.0,
                "specialization_clip_norm": 1.0,
            }
            if "poly2cr" in args.methods
            else None,
            "study_type": "small hand-authored synthetic passage case study, not a paper reproduction",
        }
    )
    versions = {}
    for package in ("torch", "transformers", "mttl", "huggingface-hub"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed as a package"
    try:
        config["repository_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parents[2], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        config["repository_commit"] = None
    config["versions"] = versions
    source_root = Path(__file__).parents[2]
    source_files = [
        "projects/poly_encoding/case_study.py",
        "projects/poly_encoding/data.py",
        "projects/poly_encoding/alignment.py",
        "projects/poly_encoding/common_residual.py",
        "mttl/models/expert_model.py",
        "mttl/models/containers/lora_containers.py",
        "mttl/models/containers/selectors/poly_selector.py",
        "mttl/models/modifiers/lora.py",
    ]
    config["source_sha256"] = {
        name: hashlib.sha256((source_root / name).read_bytes()).hexdigest()
        for name in source_files
    }
    try:
        config["repository_status"] = subprocess.check_output(
            ["git", "status", "--short"], cwd=source_root, text=True
        ).splitlines()
        config["tracked_diff_sha256"] = hashlib.sha256(
            subprocess.check_output(
                ["git", "diff", "--binary", "HEAD"], cwd=source_root
            )
        ).hexdigest()
    except (OSError, subprocess.CalledProcessError):
        config["repository_status"] = None
        config["tracked_diff_sha256"] = None
    config["tokenizer_commit"] = tokenizer.init_kwargs.get("_commit_hash")
    write_json(args.output_dir / "config.json", config)
    reference_factors = None
    if args.poly_init == "shared-centered" and any(
        method in ("poly1", "poly2", "poly3") for method in args.methods
    ):
        from .alignment import capture_reference_factors

        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        reference_model = build_adapter_model(
            base, "shared", doc_ids, args.rank, args.alpha
        ).to(device)
        reference_factors = capture_reference_factors(reference_model)
        reference_model.clear_experts()
        del reference_model
    summary = {}
    for method in args.methods:
        start = time.perf_counter()
        print(f"Starting {method}", flush=True)
        method_dir = args.output_dir / method
        method_dir.mkdir()
        log = []
        model = base
        if method not in ("base", "context"):
            torch.manual_seed(args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args.seed)
            model = build_adapter_model(
                base,
                method,
                doc_ids,
                args.rank,
                args.alpha,
                residual_scale=args.poly_residual_scale,
                initialization_seed=args.seed,
            ).to(device)
            if method == "poly2cr":
                write_json(
                    method_dir / "initialization.json",
                    model._common_residual_initialization,
                )
            elif method.startswith("poly") and reference_factors is not None:
                from .alignment import initialize_centered_skills

                initialization = initialize_centered_skills(
                    model,
                    reference_factors,
                    residual_scale=args.poly_residual_scale,
                    seed=args.seed,
                )
                write_json(method_dir / "initialization.json", initialization)
            log = train(model, encoded, args, device)
            state = adapter_state(model)
            checkpoint_path = method_dir / "adapter.pt"
            torch.save(
                {
                    "state_dict": state,
                    "method": method,
                    "doc_ids": doc_ids,
                    "model": args.model,
                    "rank": args.rank,
                    "alpha": args.alpha,
                    "dataset_sha256": validation["dataset_sha256"],
                    "poly_init": "common-residual"
                    if method == "poly2cr"
                    else (args.poly_init if method.startswith("poly") else None),
                    "poly_residual_scale": args.poly_residual_scale,
                    "initialization_seed": args.seed,
                    "freeze_specialization": args.freeze_specialization,
                },
                checkpoint_path,
            )
            storage = {
                "adapter_parameters": sum(
                    p.numel()
                    for n, p in state.items()
                    if "module_logits" not in n.split(".")
                ),
                "router_parameters": sum(
                    p.numel()
                    for n, p in state.items()
                    if "module_logits" in n.split(".")
                ),
                "total_parameters": sum(p.numel() for p in state.values()),
                "tensor_bytes": sum(
                    p.numel() * p.element_size() for p in state.values()
                ),
                "checkpoint_bytes": checkpoint_path.stat().st_size,
            }
            write_json(
                method_dir / "routing.json", routing_weights(model, method, doc_ids)
            )
            del state
        else:
            storage = {
                "adapter_parameters": 0,
                "router_parameters": 0,
                "total_parameters": 0,
                "tensor_bytes": 0,
                "checkpoint_bytes": 0,
            }
        predictions = evaluate(model, tokenizer, documents, method, args, device)
        write_json(method_dir / "predictions.json", predictions)
        metrics = {
            **summarize_predictions(predictions),
            **storage,
            "elapsed_seconds": time.perf_counter() - start,
            "train_log": log,
            "training_sequences_seen": len(encoded) * args.epochs if log else 0,
            "training_tokens_seen": config["training_tokens_per_epoch"] * args.epochs
            if log
            else 0,
        }
        write_json(method_dir / "metrics.json", metrics)
        summary[method] = metrics
        if method not in ("base", "context"):
            model.clear_experts()
            del model
            base.requires_grad_(False)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if "lora" in summary:
            baseline = summary["lora"]["total_parameters"]
            for measured in summary.values():
                measured["parameter_fraction_of_lora"] = (
                    measured["total_parameters"] / baseline
                )
        write_json(args.output_dir / "summary.json", summary)
        print(
            json.dumps({"method": method, **metrics["overall"], **storage}), flush=True
        )


if __name__ == "__main__":
    main()
