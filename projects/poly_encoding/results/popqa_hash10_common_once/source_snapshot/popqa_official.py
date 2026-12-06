"""Run the unmodified official P-RAG PopQA encoder and evaluator.

The external checkout supplies prompts, tokenization, training and scoring. This
wrapper changes file locations only, and creates/unloads the common initial
adapter before invoking the official encoder to avoid its nested first-run wrap.
"""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace


MODEL_ALIAS = "qwen2.5-1.5b-instruct"


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def initial_adapter_path(offline_root):
    return Path(offline_root) / "offline" / MODEL_ALIAS / "rank=2_alpha=32" / "base_weight"


def official_arguments(args):
    """Use exactly the published encoder/inference argument names and values."""
    return SimpleNamespace(
        model_name=MODEL_ALIAS,
        dataset="popqa",
        data_type=None,
        with_cot=False,
        sample=args.sample,
        augment_model=MODEL_ALIAS,
        per_device_train_batch_size=1,
        num_train_epochs=args.epochs,
        learning_rate=0.0003,
        lora_rank=2,
        lora_alpha=32,
        max_new_tokens=20,
        inference_method=args.inference_method,
    )


class _Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, value):
        result = self.stream.write(value)
        self.log.write(value)
        return result

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def isatty(self):
        return False


@contextmanager
def _action_log(path):
    with Path(path).open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(_Tee(sys.stdout, log)), redirect_stderr(_Tee(sys.stderr, log)):
            yield


def _seed():
    import numpy as np
    import torch

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def _initialize(official, offline_root):
    """Match encode.main's base-weight creation, then release its PEFT wrapper."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    destination = initial_adapter_path(offline_root)
    weights = destination / "adapter_model.safetensors"
    if weights.is_file():
        return {"created": False, "path": str(destination), "sha256": _sha256(weights)}
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Incomplete initial adapter directory: {destination}")
    _seed()
    model, tokenizer, _ = official.utils.get_model(MODEL_ALIAS)
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=["down_proj", "gate_proj", "up_proj"],
        inference_mode=False,
        r=2,
        lora_alpha=32,
        lora_dropout=0,
    )
    wrapped = get_peft_model(model, config)
    wrapped.is_parallelizable = True
    wrapped.model_parallel = True
    destination.mkdir(parents=True, exist_ok=True)
    wrapped.save_pretrained(destination)
    backbone = wrapped.unload()
    del wrapped, backbone, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    if not weights.is_file():
        raise FileNotFoundError(f"Initial adapter was not saved: {weights}")
    return {"created": True, "path": str(destination), "sha256": _sha256(weights)}


def _versions():
    result = {"python": sys.version}
    for package in ("torch", "transformers", "peft", "numpy", "accelerate", "safetensors"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def _model_metadata(path):
    """Record lightweight model/tokenizer files; do not copy backbone weights."""
    path = Path(path)
    names = ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors.index.json")
    return {
        "path": str(path.resolve()),
        "files_sha256": {name: _sha256(path / name) for name in names if (path / name).is_file()},
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--action", choices=("init", "encode", "inference", "all"), default="all")
    parser.add_argument("--inference-method", choices=("prag", "combine", "icl"), default="prag")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--offline-root", type=Path)
    parser.add_argument("--official-commit")
    args = parser.parse_args(argv)
    if not 1 <= args.sample <= 300 or args.epochs < 1:
        parser.error("sample must be between 1 and 300; epochs must be positive")
    args.official_root = args.official_root.resolve()
    args.model_path = args.model_path.resolve()
    args.output_dir = args.output_dir.resolve()
    args.offline_root = (args.offline_root or args.official_root).resolve()
    if not (args.model_path / "config.json").is_file():
        parser.error("model-path must be a local Hugging Face model directory")
    if not (args.official_root / "src" / "encode.py").is_file():
        parser.error("official-root must contain the external PRAG checkout")
    return args


def main(argv=None):
    args = parse_args(argv)
    from .popqa_data import load_official_modules, load_popqa

    data_path = args.official_root / "data_aug" / "popqa" / MODEL_ALIAS / "total.json"
    data = load_popqa(data_path, sample=args.sample)
    official = load_official_modules(args.official_root)
    # Modules import ROOT_DIR by value. The cached published corpus stays at the
    # external checkout, while trained adapters and predictions may live elsewhere.
    for module in (official.root_dir_path, official.prompt_template, official.utils, official.encode, official.inference):
        module.ROOT_DIR = str(args.offline_root)
    official.utils.DATA_ROOT_DIR = str(args.official_root / "data_aug")
    original_get_model_path = official.utils.get_model_path
    official.utils.get_model_path = lambda name: str(args.model_path) if name == MODEL_ALIAS else original_get_model_path(name)
    payload = official_arguments(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.offline_root.mkdir(parents=True, exist_ok=True)
    commit = args.official_commit
    if commit is None:
        try:
            commit = subprocess.check_output(
                ["git", "-C", str(args.official_root), "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL, text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            commit = None
    provenance = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "action": args.action,
        "official_commit": commit,
        "official_source_sha256": official.source_sha256,
        "wrapper_sha256": _sha256(__file__),
        "dataset_sha256": _sha256(data_path),
        "questions": len(data),
        "passage_occurrences": sum(len(row["passages"]) for row in data),
        "arguments": vars(payload),
        "model": _model_metadata(args.model_path),
        "versions": _versions(),
        "offline_root": str(args.offline_root),
        "protocol": {
            "backbone_dtype": "float32",
            "seed": 42,
            "training_sequence_length": 3000,
            "optimizer": "Official torch.optim.AdamW defaults; lr=0.0003",
            "gradient_clipping": None,
            "training_and_scoring": "Unmodified external encode.main and inference.main",
            "only_adaptations": ["Map model alias to local weights", "Relocate offline/output root", "Precreate and unload the initial adapter to avoid nested first-run wrapping"],
            "epoch_note": "v1 text specifies 1 epoch; current upstream PopQA shell script specifies 2",
        },
    }
    _write_json(args.output_dir / "config.json", {"cli": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, "official_arguments": vars(payload)})
    _write_json(args.output_dir / "provenance.json", provenance)
    actions = ("init", "encode", "inference") if args.action == "all" else (args.action,)
    results = {}
    for action in actions:
        started = time.perf_counter()
        record = {"action": action, "started_utc": datetime.now(timezone.utc).isoformat()}
        with _action_log(args.output_dir / f"{action}.log"):
            try:
                _seed()
                if action in ("init", "encode"):
                    record["initial_adapter"] = _initialize(official, args.offline_root)
                if action == "encode":
                    _seed()
                    official.encode.main(payload)
                elif action == "inference":
                    _seed()
                    official.inference.main(payload)
                record["status"] = "complete"
            except BaseException as error:
                record.update(status="failed", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                record["elapsed_seconds"] = time.perf_counter() - started
                _write_json(args.output_dir / f"{action}_timing.json", record)
                print(json.dumps(record), flush=True)
        results[action] = record
    _write_json(args.output_dir / "completed_actions.json", results)


if __name__ == "__main__":
    main()
