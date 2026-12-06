"""Postprocess verified topic-probe outputs; never run or change an experiment."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def plot_study(root, nuisance_only=False):
    root = Path(root)
    output = root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    route_path = root / "exports/routes.json"
    banks = sorted(json.loads(route_path.read_text())["runs"]["hash10"]["banks"], key=lambda row: row["bank_id"])
    q = np.asarray([bank["q"] for bank in banks], dtype=float)
    if q.ndim != 3 or q.shape[1] != 10 or not np.isfinite(q).all():
        raise ValueError("Expected complete ten-document hash10 banks")
    rms = np.sqrt(np.mean(q*q, axis=2))
    deviation = rms.std(axis=1, keepdims=True)
    normalized = np.divide(rms-rms.mean(axis=1, keepdims=True), deviation, out=np.zeros_like(rms), where=deviation > 0)
    inputs = {str(route_path.relative_to(root)): _sha(route_path)}
    bootstrap_path = root / "semantic/bootstrap_indices.json.gz"
    if bootstrap_path.exists():
        with gzip.open(bootstrap_path, "rt") as stream:
            bootstrap = np.asarray(json.load(stream)["hash10"], dtype=int)
        inputs[str(bootstrap_path.relative_to(root))] = _sha(bootstrap_path)
        bootstrap_note = "Reuse bank indices from the fixed semantic analysis"
    else:
        bootstrap = np.random.default_rng(42).integers(0, len(banks), size=(10000, len(banks)))
        bootstrap_note = "NumPy default_rng(42), 10000 bank resamples"
    if bootstrap.ndim != 2 or bootstrap.shape[1] != len(banks) or bootstrap.min() < 0 or bootstrap.max() >= len(banks):
        raise ValueError("Bootstrap indices do not match bank order")
    data = {
        "description": "Descriptive association with original within-bank training order; not a causal order experiment",
        "bank_ids": [bank["bank_id"] for bank in banks], "document_ids_training_order": [bank["document_ids"] for bank in banks],
        "position_one_based": list(range(1, 11)), "route_rms_by_bank": rms.tolist(),
        "normalization": "Within each bank, center document RMS values and divide by population SD; constant banks contribute zero",
        "constant_banks": int(np.count_nonzero(deviation == 0)),
        "interval": "Pointwise 95% percentile bank-bootstrap interval of the equal-bank mean; NumPy linear quantiles",
        "bootstrap": bootstrap_note, "series": {},
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4))
    for axis, name, values, ylabel in zip(axes, ("raw", "within_bank_normalized"), (rms, normalized), ("Route RMS across 84 adapted modules", "Within-bank standardized route RMS")):
        mean = values.mean(axis=0)
        low, high = np.quantile(values[bootstrap].mean(axis=1), [0.025, 0.975], axis=0)
        x = np.arange(1, 11)
        axis.plot(x, mean, "o-", color="#39738d", markersize=4)
        axis.fill_between(x, low, high, alpha=0.2, color="#39738d")
        axis.set(xlabel="Document training position within bank", ylabel=ylabel, xticks=x)
        axis.grid(axis="y", alpha=0.18)
        data["series"][name] = {"mean": mean.tolist(), "ci95_low": low.tolist(), "ci95_high": high.tolist()}
    fig.suptitle("Training order and learned routes: association, not causality", fontsize=12)
    fig.tight_layout()
    fig.savefig(output / "training_order_routes.png", dpi=180)
    plt.close(fig)
    _write(output / "training_order_routes_data.json", data)
    products = ["training_order_routes.png", "training_order_routes_data.json"]
    qa_status = "omitted_by_flag" if nuisance_only else "waiting_for_both_verified_runs"
    verification_paths = [root / run / "verification.json" for run in ("hash10", "query3")]
    if not nuisance_only and all(path.exists() for path in verification_paths):
        qa = {"scope": "Parameter-only PopQA, 300 queries per arm; all prespecified arms shown separately", "panels": {}}
        for run, verification_path in zip(("hash10", "query3"), verification_paths):
            verification = json.loads(verification_path.read_text())
            if not verification["passed"]:
                raise ValueError(f"Cannot plot an unverified {run} run")
            inputs[str(verification_path.relative_to(root))] = _sha(verification_path)
            rows = []
            for arm in verification["arms_completed"]:
                path = root / run / "arms" / arm / "metrics.json"
                metrics = json.loads(path.read_text())
                if metrics["arm"] != arm or metrics["n"] != 300:
                    raise ValueError(f"Unexpected metrics for {run}/{arm}")
                rows.append({"arm": arm, "em_percent": 100*float(metrics["em"]), "f1_percent": 100*float(metrics["f1"])})
                inputs[str(path.relative_to(root))] = _sha(path)
            qa["panels"][run] = rows
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), sharey=True)
        top = max(max(row[metric] for rows in qa["panels"].values() for row in rows) for metric in ("em_percent", "f1_percent"))
        for axis, run, capacity in zip(axes, ("hash10", "query3"), ("90 banks, 180 experts", "300 banks, 600 experts")):
            rows = qa["panels"][run]
            x = np.arange(len(rows))
            axis.bar(x-0.18, [row["em_percent"] for row in rows], 0.36, label="EM", color="#39738d")
            axis.bar(x+0.18, [row["f1_percent"] for row in rows], 0.36, label="F1", color="#bd522d")
            axis.set_xticks(x, [row["arm"].replace("_", " ") for row in rows], rotation=35, ha="right")
            axis.set(title=f"{run}: {capacity}\nSame frozen checkpoint pool across all arms", ylim=(0, max(5, top*1.2)))
            axis.grid(axis="y", alpha=0.18)
            axis.legend(frameon=False)
        axes[0].set_ylabel("Official score (%)")
        fig.suptitle("Frozen-route QA ablations: every prespecified arm", fontsize=13)
        fig.tight_layout()
        fig.savefig(output / "qa_ablation.png", dpi=180)
        plt.close(fig)
        _write(output / "qa_ablation_data.json", qa)
        products += ["qa_ablation.png", "qa_ablation_data.json"]
        qa_status = "both_runs_verified_all_arms_plotted"
    manifest = {"source_sha256": _sha(__file__), "input_sha256": inputs, "qa_status": qa_status, "outputs": {name: _sha(output/name) for name in products}}
    _write(output / "plots_manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--nuisance-only", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(plot_study(args.root, args.nuisance_only)))


if __name__ == "__main__":
    main()
