"""Export frozen document routes and low-rank update geometry without a GPU."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from .popqa_common_once import _sha, _write


def factor_inner(a, b, c, d):
    """Frobenius inner product of AB and CD using only rank-sized products."""
    return float(((a.T @ c) * (b @ d.T)).sum())


def update_gram(ac, bc, da, db):
    ac, bc, da, db = [value.double() for value in (ac, bc, da, db)]
    xx = factor_inner(ac, db, ac, db) + factor_inner(da, bc, da, bc) + 2 * factor_inner(ac, db, da, bc)
    xy = factor_inner(ac, db, da, db) + factor_inner(da, bc, da, db)
    yy = factor_inner(da, db, da, db)
    return max(xx, 0.0), xy, max(yy, 0.0)


def export_run(run):
    config = json.loads((run / "config.json").read_text())
    manifest = json.loads((run / "dataset_manifest.json").read_text())
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    for name, expected in config["source_sha256"].items():
        if _sha(Path(__file__).parent / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    records, layer_names = [], None
    for i, members in enumerate(manifest["group_memberships"]):
        path = run / "banks" / f"bank_{i:03d}" / "adapter.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["protocol_sha256"] != fingerprint or checkpoint["doc_ids"] != members:
            raise ValueError(f"Checkpoint protocol/doc order mismatch: {path}")
        state = checkpoint["state_dict"]
        names = sorted(key.removesuffix(".common_a") for key in state if key.endswith(".common_a"))
        if len(names) != 84 or layer_names not in (None, names):
            raise ValueError("Expected the same 84 adapted modules in every bank")
        layer_names = names
        qs, gram = [], {"xx": [], "xy": [], "yy": []}
        for name in names:
            logits = state[f"{name}.selector.module_logits"][:len(members)]
            weights = logits.sigmoid()
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-8)
            qs.append(weights[:, 0] - weights[:, 1])
            values = update_gram(*(state[f"{name}.{key}"] for key in ("common_a", "common_b", "residual_a", "residual_b")))
            for key, value in zip(gram, values):
                gram[key].append(value)
        records.append({"bank_id": f"bank_{i:03d}", "document_ids": members, "q": torch.stack(qs, 1).tolist(), "gram": gram, "checkpoint_sha256": _sha(path)})
        if (i + 1) % 25 == 0:
            print(json.dumps({"event": "export", "run": run.name, "banks": i + 1}), flush=True)
    return {"config_sha256": _sha(run / "config.json"), "layer_names": layer_names, "banks": records}


def main(argv=None):
    from transformers import AutoTokenizer
    from .popqa_data import DEFAULT_AUGMENT_MODEL, document_occurrences, load_official_modules, load_popqa

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hash-run", "query-run", "official-root", "model", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Export output must be new or empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = Path(__file__).with_name("topic_probe_protocol.json")
    _write(args.output_dir / "preregistered_protocol.json", json.loads(protocol.read_text()))
    runs = {"hash10": args.hash_run, "query3": args.query_run}
    exported = {key: export_run(path) for key, path in runs.items()}
    _write(args.output_dir / "routes.json", {
        "schema": "poly_topic_routes_v1", "runs": exported,
        "source": {"module_sha256": _sha(__file__), "protocol_sha256": _sha(protocol)},
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "numpy", "scipy", "scikit-learn")},
    })
    data_path = args.official_root / "data_aug/popqa" / DEFAULT_AUGMENT_MODEL / "total.json"
    data = load_popqa(data_path, expected_questions=300)
    modules = load_official_modules(args.official_root)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    documents = []
    for doc in document_occurrences(data):
        aug = {"passage": doc["passage"], f"{DEFAULT_AUGMENT_MODEL}_rewrite": doc["rewrite"], f"{DEFAULT_AUGMENT_MODEL}_qa": doc["qa"]}
        sequences = modules.encode.get_train_data(DEFAULT_AUGMENT_MODEL, [aug], tokenizer, SimpleNamespace(with_cot=False))
        documents.append({
            **{key: doc[key] for key in ("doc_id", "passage", "passage_sha256", "content_sha256", "question_index", "pid")},
            "training_text": "\n".join(tokenizer.decode(ids[:3000], skip_special_tokens=False) for ids in sequences),
            "training_nonpadding_tokens": sum(min(len(ids), 3000) for ids in sequences),
        })
    if sum(doc["training_nonpadding_tokens"] for doc in documents) != 913315:
        raise ValueError("Reconstructed training exposure differs from frozen audit")
    _write(args.output_dir / "documents.json", {"dataset_sha256": _sha(data_path), "documents": documents, "training_text_scope": "Decoded actual five official training sequences after truncation; special tokens retained; no benchmark question or gold answer added"})
    print(json.dumps({"event": "export_complete", "documents": len(documents)}), flush=True)


if __name__ == "__main__":
    main()
