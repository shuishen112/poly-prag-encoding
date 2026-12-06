"""Test bank-local text/route association without changing Poly checkpoints.

The primary semantic reference is corpus-wide article-only LDA (K=8, seed=42).
Its topics supply an external text similarity, not labels assigned to experts.
All Poly comparisons and resampling remain within the original adapter banks.
"""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata


VECTOR_CONFIG = {
    "stop_words": "english", "min_df": 3, "max_df": 0.9,
    "max_features": 5000, "token_pattern": r"(?u)\b[^\W\d_]{3,}\b",
}
PRIMARY_REFERENCE = "article_lda_k8_seed42"
MASK_NAMES = ("no_exact_duplicates", "all_pairs", "no_exact_or_high_tfidf")
SCALE = 16.0


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _write_gzip(path, value):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rng(seed, *labels):
    """Stable independent streams; insensitive to the order banks are visited."""
    key = json.dumps([int(seed), *labels], separators=(",", ":")).encode()
    entropy = int.from_bytes(hashlib.sha256(key).digest()[:16], "big")
    return np.random.default_rng(entropy)


def normalized_ranks(values):
    values = np.asarray(values, dtype=np.float64)
    ranks = rankdata(values, axis=-1, method="average")
    centered = ranks - ranks.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(centered, axis=-1, keepdims=True)
    normalized = np.divide(centered, norm, out=np.zeros_like(centered), where=norm > 0)
    return normalized, np.squeeze(norm == 0, axis=-1)


def spearman_or_zero(first, second, minimum_pairs=3):
    """A constant or insufficient bank contributes zero, never disappears."""
    if len(first) < minimum_pairs:
        return 0.0, "insufficient_pairs"
    a, ca = normalized_ranks(first)
    b, cb = normalized_ranks(second)
    if bool(ca) or bool(cb):
        status = "constant_both" if bool(ca) and bool(cb) else ("constant_text" if bool(ca) else "constant_geometry")
        return 0.0, status
    return float(np.clip(a @ b, -1, 1)), "ok"


def bank_distances(q, gram, scaling=SCALE):
    """Pair distances from routes and unmaterialized weight-update differences.

    W(qd)-W(qe)=(qd-qe)X+(qd²-qe²)Y. The exported Gram entries are
    ||X||F², <X,Y>, ||Y||F² before the original alpha/rank scale.
    """
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or not np.isfinite(q).all() or np.max(np.abs(q)) > 1.000001:
        raise ValueError("Expected finite document-by-layer routes in [-1,1]")
    xx, xy, yy = (np.asarray(gram[key], dtype=np.float64) for key in ("xx", "xy", "yy"))
    if any(value.shape != (q.shape[1],) or not np.isfinite(value).all() for value in (xx, xy, yy)):
        raise ValueError("Gram arrays must match the layer dimension")
    if np.any(xx < 0) or np.any(yy < 0):
        raise ValueError("Squared Frobenius norms cannot be negative")
    if np.any(xy * xy > xx * yy + 1e-9 * np.maximum(1, xx * yy)):
        raise ValueError("Invalid Frobenius Gram matrix")
    difference = q[:, None, :] - q[None, :, :]
    squared_difference = q[:, None, :] ** 2 - q[None, :, :] ** 2
    route = np.mean(difference ** 2, axis=-1)
    terms = difference ** 2 * xx + 2 * difference * squared_difference * xy + squared_difference ** 2 * yy
    update = scaling ** 2 * np.mean(terms, axis=-1)
    tolerance = 1e-9 * max(1.0, float(np.max(np.abs(update))))
    if float(update.min()) < -tolerance:
        raise ValueError("Negative update distance beyond roundoff")
    return {"route": route, "update": np.maximum(update, 0)}


def derangement_assignment(distance, *, far=False):
    distance = np.asarray(distance, dtype=np.float64)
    if distance.ndim != 2 or distance.shape[0] != distance.shape[1] or len(distance) < 2:
        raise ValueError("Assignment requires at least two documents")
    cost = (-distance if far else distance).copy()
    np.fill_diagonal(cost, np.inf)
    rows, columns = linear_sum_assignment(cost)
    assignment = np.empty(len(distance), dtype=int)
    assignment[rows] = columns
    if len(set(assignment.tolist())) != len(distance) or np.any(assignment == np.arange(len(distance))):
        raise ValueError("Donors must form a full derangement")
    return assignment


def _early_donor_maps(exported, documents, references, output):
    """Publish immutable text-only assignments before slower secondary work."""
    if "hash10" not in exported["runs"]:
        raise ValueError("The primary hash10 run is required")
    index = {row["doc_id"]: i for i, row in enumerate(documents)}
    maps = {"hash10": {"topic_near": {}, "topic_far": {}}}
    for bank in sorted(exported["runs"]["hash10"]["banks"], key=lambda row: row["bank_id"]):
        ids = bank["document_ids"]
        selected = np.array([index[doc] for doc in ids])
        similarity = references[PRIMARY_REFERENCE]["similarity"][np.ix_(selected, selected)]
        distance = np.sqrt(np.maximum(0, 1-similarity))
        for mode, far in (("topic_near", False), ("topic_far", True)):
            donors = derangement_assignment(distance, far=far)
            maps["hash10"][mode][bank["bank_id"]] = {doc: ids[int(donor)] for doc, donor in zip(ids, donors)}
    _write(output / "intervention_maps.json", maps)
    _write(output / "intervention_ready.json", {
        "ready": True, "created_utc": datetime.now(timezone.utc).isoformat(),
        "reference": PRIMARY_REFERENCE, "outcomes_used": False,
        "maps_sha256": _sha(output / "intervention_maps.json"),
        "primary_text_model_sha256": _sha(output / "primary_article_lda8.json"),
        "analysis_plan_sha256": _sha(output / "analysis_plan.json"),
    })
    print(json.dumps({"event": "intervention_maps_ready", "path": str(output / "intervention_maps.json")}), flush=True)


def _fit_references(documents, output, include_training_text, on_primary=None):
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
    from scipy.sparse import save_npz

    references, topic_models, vectorizers = {}, {}, {}
    sources = {"article": [row["passage"] for row in documents]}
    if include_training_text:
        sources["training_text"] = [row["training_text"] for row in documents]
    for source, texts in sources.items():
        vectorizer = CountVectorizer(**VECTOR_CONFIG)
        counts = vectorizer.fit_transform(texts)
        terms = vectorizer.get_feature_names_out().tolist()
        save_npz(output / f"{source}_count_matrix.npz", counts)
        vectorizers[source] = {"parameters": VECTOR_CONFIG, "vocabulary": terms, "matrix_shape": list(counts.shape)}
        tfidf = TfidfTransformer().fit_transform(counts)
        references[f"{source}_tfidf"] = {"similarity": np.clip((tfidf @ tfidf.T).toarray(), 0, 1)}
        specifications = [(8, 42), (4, 42), (12, 42), (8, 43)] if source == "article" else [(8, 42)]
        for k, seed in specifications:
            name = f"{source}_lda_k{k}_seed{seed}"
            model = LatentDirichletAllocation(n_components=k, random_state=seed, learning_method="batch", max_iter=50)
            theta = model.fit_transform(counts)
            root = np.sqrt(theta)
            root /= np.linalg.norm(root, axis=1, keepdims=True)
            references[name] = {"similarity": np.clip(root @ root.T, 0, 1), "theta": theta}
            topic_models[name] = {
                "k": k, "seed": seed, "learning_method": "batch", "max_iter": 50,
                "theta": theta.tolist(), "components": model.components_.tolist(),
                "top_words": [[{"word": terms[j], "weight": float(topic[j])} for j in np.argsort(topic)[-15:][::-1]] for topic in model.components_],
            }
            print(json.dumps({"event": "semantic_reference_fitted", "reference": name}), flush=True)
            if name == PRIMARY_REFERENCE:
                _write(output / "primary_article_lda8.json", {"document_ids": [row["doc_id"] for row in documents], "model": topic_models[name]})
                if on_primary is not None:
                    on_primary(references)
    _write(output / "text_vectorizers.json", vectorizers)
    _write(output / "lda_topics_theta.json", {"document_ids": [row["doc_id"] for row in documents], "models": topic_models})
    return references


def _summarize(observed, null, bootstrap_indices, statuses):
    observed = np.asarray(observed, dtype=np.float64)
    value = float(observed.mean())
    boot = observed[bootstrap_indices].mean(axis=1)
    null = np.asarray(null, dtype=np.float64)
    return {
        "mean_bank_spearman": value,
        "bank_bootstrap_ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "one_sided_permutation_p_positive": float((1 + np.count_nonzero(null >= value)) / (len(null) + 1)),
        "two_sided_permutation_p_zero": float((1 + np.count_nonzero(np.abs(null) >= abs(value))) / (len(null) + 1)),
        "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)) if len(null) > 1 else 0.0,
        "banks": len(observed),
        "status_counts": {name: statuses.count(name) for name in sorted(set(statuses))},
        "constant_geometry_banks": statuses.count("constant_geometry") + statuses.count("constant_both"),
        "constant_text_banks": statuses.count("constant_text") + statuses.count("constant_both"),
        "insufficient_pair_banks": statuses.count("insufficient_pairs"),
        "positive_banks": int(np.count_nonzero(observed > 0)), "negative_banks": int(np.count_nonzero(observed < 0)),
    }, boot


def analyze_probe(routes_path, documents_path, output_dir, *, permutations=1999, bootstraps=10000, seed=42, include_training_text=True):
    """Write reproducible H1 statistics and text-only causal donor assignments."""
    routes_path, documents_path, output = map(Path, (routes_path, documents_path, output_dir))
    if permutations < 1 or bootstraps < 1:
        raise ValueError("Resampling counts must be positive")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "analysis_plan.json").exists():
        raise FileExistsError("Use a new output directory to preserve the preregistered plan")
    exported = json.loads(routes_path.read_text())
    source_documents = json.loads(documents_path.read_text())
    documents = sorted(source_documents["documents"], key=lambda row: row["doc_id"])
    document_index = {row["doc_id"]: i for i, row in enumerate(documents)}
    if len(document_index) != len(documents) or exported["schema"] != "poly_topic_routes_v1":
        raise ValueError("Duplicate document IDs or unsupported route export")
    _write(output / "analysis_plan.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "primary": {"run": "hash10", "reference": PRIMARY_REFERENCE, "geometry": "route", "mask": "no_exact_duplicates", "alternative": "positive association"},
        "secondary": ["query3", "update geometry", "TF-IDF", "article LDA K4/K12 and K8 seed43", "all pairs", "TF-IDF cosine >0.8 removed", "actual training text references", "training-order/token nuisances"],
        "statistic": "Equal-bank mean Spearman(text similarity, negative mean squared route/update distance); rank after applying each fixed text mask",
        "constant_rule": "Fewer than3 pairs or a constant text/geometry vector contributes correlation0; all banks retained",
        "null": "Independently permute complete document rows within each bank; same permutations across references/geometries/masks",
        "permutations": permutations, "bootstrap_replicates": bootstraps, "seed": seed,
        "rng": "NumPy default_rng seeded by first128 bits(big-endian) of SHA256(compact JSON [seed,stream labels]); labels [permutation,run,bank] or [bootstrap,run]",
        "bootstrap": "Resample banks with replacement; equal bank weighting; percentile95% CI with NumPy linear quantiles",
        "one_sided_p": "(1+count(null>=observed))/(1+permutations); primary unadjusted; all other comparisons sensitivity/descriptive",
        "vectorizer": VECTOR_CONFIG, "lda": {"learning_method": "batch", "max_iter": 50},
        "semantic_similarity": "Cosine of sqrt(theta), i.e. Bhattacharyya coefficient; TF-IDF cosine as lexical reference",
        "functional_geometry": "Original scale16 squared times mean across adapted modules of Frobenius squared update differences; pure common term cancels",
        "donors": "Primary article LDA only; per-bank minimum/maximum total Hellinger distance bijective assignment with diagonal forbidden; fixed before QA outcomes",
        "include_training_text": include_training_text,
        "inputs": {"routes_sha256": _sha(routes_path), "documents_sha256": _sha(documents_path), "analysis_source_sha256": _sha(__file__)},
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "matplotlib")},
    })
    for source, name in ((routes_path, "route_inputs.json"), (documents_path, "document_inputs.json")):
        if source.resolve() != (output / name).resolve():
            shutil.copyfile(source, output / name)
    references = _fit_references(
        documents, output, include_training_text,
        on_primary=lambda references: _early_donor_maps(exported, documents, references, output),
    )
    summary, per_bank, pair_artifacts, permutation_artifacts, distributions = {}, {}, {}, {}, {}
    bootstrap_artifacts = {}
    interventions, intervention_diagnostics, nuisance_summary = {}, {}, {}
    for run_name in sorted(exported["runs"]):
        run = exported["runs"][run_name]
        banks = sorted(run["banks"], key=lambda bank: bank["bank_id"])
        if not banks:
            raise ValueError("Each run must contain banks")
        layer_count = len(run["layer_names"])
        seen = [doc for bank in banks for doc in bank["document_ids"]]
        if len(set(seen)) != len(seen) or set(seen) != set(document_index):
            raise ValueError(f"Run {run_name} must cover each document occurrence once")
        bootstrap_indices = _rng(seed, "bootstrap", run_name).integers(0, len(banks), size=(bootstraps, len(banks)))
        bootstrap_artifacts[run_name] = bootstrap_indices.tolist()
        entries, bank_records, bank_pairs, bank_permutations, nuisance = {}, [], [], {}, {}
        if run_name == "hash10":
            interventions[run_name] = {"topic_near": {}, "topic_far": {}}
            intervention_diagnostics[run_name] = {"topic_near": [], "topic_far": []}
        for bank in banks:
            bank_id, ids = bank["bank_id"], bank["document_ids"]
            indices = np.array([document_index[doc] for doc in ids], dtype=int)
            q = np.asarray(bank["q"], dtype=np.float64)
            if q.shape != (len(ids), layer_count):
                raise ValueError(f"Route shape mismatch at {run_name}/{bank_id}")
            distances = bank_distances(q, bank["gram"])
            i, j = np.triu_indices(len(ids), 1)
            if len(i) == 0:
                raise ValueError("A semantic bank requires at least two documents")
            exact_duplicate = np.array([documents[indices[a]]["passage_sha256"] == documents[indices[b]]["passage_sha256"] for a, b in zip(i, j)])
            lexical = references["article_tfidf"]["similarity"][np.ix_(indices, indices)]
            masks = {
                "all_pairs": np.ones(len(i), dtype=bool),
                "no_exact_duplicates": ~exact_duplicate,
                "no_exact_or_high_tfidf": (~exact_duplicate) & (lexical[i, j] <= 0.8),
            }
            rng = _rng(seed, "permutation", run_name, bank_id)
            permuted = np.stack([rng.permutation(len(ids)) for _ in range(permutations)])
            bank_permutations[bank_id] = permuted.tolist()
            record = {"bank_id": bank_id, "document_ids": ids, "statistics": {}}
            pairs = {
                "bank_id": bank_id, "document_ids": ids, "pair_indices": np.stack((i, j), axis=1).tolist(),
                "masks": {name: value.tolist() for name, value in masks.items()},
                "distance_squared": {name: value[i, j].tolist() for name, value in distances.items()},
                "text_similarity": {},
            }
            similarities = {name: reference["similarity"][np.ix_(indices, indices)][i, j] for name, reference in references.items()}
            pairs["text_similarity"] = {name: value.tolist() for name, value in similarities.items()}
            for geometry, matrix in distances.items():
                observed_y = -matrix[i, j]
                null_y = -matrix[permuted[:, i], permuted[:, j]]
                for mask_name in MASK_NAMES:
                    mask = masks[mask_name]
                    null_rank = normalized_ranks(null_y[:, mask])[0] if np.count_nonzero(mask) >= 3 else None
                    names = list(similarities)
                    if null_rank is not None:
                        text_ranks = np.stack([normalized_ranks(similarities[name][mask])[0] for name in names], axis=1)
                        # Avoid thousands of tiny threaded BLAS calls.
                        null_scores = np.einsum("bp,pr->br", null_rank, text_ranks, optimize=False)
                    else:
                        null_scores = np.zeros((permutations, len(names)))
                    for reference_index, reference in enumerate(names):
                        x = similarities[reference]
                        key = f"{reference}/{geometry}/{mask_name}"
                        observed, status = spearman_or_zero(x[mask], observed_y[mask])
                        null = null_scores[:, reference_index]
                        entry = entries.setdefault(key, {"observed": [], "status": [], "null_sum": np.zeros(permutations)})
                        entry["observed"].append(observed)
                        entry["status"].append(status)
                        entry["null_sum"] += null
                        record["statistics"][key] = {"spearman": observed, "status": status, "pairs": int(mask.sum())}
            measures = {"route_rms": np.sqrt(np.mean(q ** 2, axis=1)), "route_mean_abs": np.mean(np.abs(q), axis=1)}
            predictors = {"training_position": np.arange(len(ids)), "training_nonpadding_tokens": np.array([documents[index]["training_nonpadding_tokens"] for index in indices])}
            record["nuisances"] = {}
            for measure, values in measures.items():
                for predictor, predictor_values in predictors.items():
                    key = f"{measure}_vs_{predictor}"
                    rho, status = spearman_or_zero(values, predictor_values)
                    nuisance.setdefault(key, {"observed": [], "status": []})["observed"].append(rho)
                    nuisance[key]["status"].append(status)
                    record["nuisances"][key] = {"spearman": rho, "status": status}
            if run_name == "hash10":
                semantic = references[PRIMARY_REFERENCE]["similarity"][np.ix_(indices, indices)]
                hellinger = np.sqrt(np.maximum(0, 1 - semantic))
                for mode, far in (("topic_near", False), ("topic_far", True)):
                    donors = derangement_assignment(hellinger, far=far)
                    interventions[run_name][mode][bank_id] = {doc: ids[int(donor)] for doc, donor in zip(ids, donors)}
                    row = np.arange(len(ids))
                    intervention_diagnostics[run_name][mode].append({
                        "bank_id": bank_id, "documents": len(ids), "bijection_derangement": True,
                        "mean_lda_hellinger_distance": float(hellinger[row, donors].mean()),
                        "mean_tfidf_cosine_distance": float((1 - lexical[row, donors]).mean()),
                        "mean_route_squared_distance": float(distances["route"][row, donors].mean()),
                        "mean_route_rms_distance": float(np.sqrt(distances["route"][row, donors]).mean()),
                        "mean_update_squared_distance": float(distances["update"][row, donors].mean()),
                        "mean_update_frobenius_distance": float(np.sqrt(distances["update"][row, donors]).mean()),
                        "exact_duplicate_donors": int(sum(documents[indices[a]]["passage_sha256"] == documents[indices[b]]["passage_sha256"] for a, b in enumerate(donors))),
                    })
            bank_records.append(record)
            bank_pairs.append(pairs)
        summary[run_name], distributions[run_name] = {}, {}
        for key, entry in entries.items():
            null = entry["null_sum"] / len(banks)
            result, boot = _summarize(entry["observed"], null, bootstrap_indices, entry["status"])
            summary[run_name][key] = result
            distributions[run_name][key] = {"permutation_mean_bank_spearman": null.tolist(), "bootstrap_mean_bank_spearman": boot.tolist()}
        nuisance_summary[run_name] = {}
        for key, entry in nuisance.items():
            values = np.asarray(entry["observed"])
            boot = values[bootstrap_indices].mean(axis=1)
            nuisance_summary[run_name][key] = {
                "mean_bank_spearman": float(values.mean()), "bank_bootstrap_ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
                "status_counts": {status: entry["status"].count(status) for status in sorted(set(entry["status"]))},
            }
        per_bank[run_name], pair_artifacts[run_name], permutation_artifacts[run_name] = bank_records, bank_pairs, bank_permutations
        print(json.dumps({"event": "semantic_run_analyzed", "run": run_name, "banks": len(banks)}), flush=True)
    if json.loads((output / "intervention_maps.json").read_text()) != interventions:
        raise ValueError("Pre-outcome donor assignments changed during analysis")
    _write(output / "intervention_diagnostics.json", intervention_diagnostics)
    _write(output / "per_bank_statistics.json", per_bank)
    _write_gzip(output / "pair_artifacts.json.gz", pair_artifacts)
    _write_gzip(output / "permutation_indices.json.gz", permutation_artifacts)
    _write_gzip(output / "bootstrap_indices.json.gz", bootstrap_artifacts)
    _write_gzip(output / "resampling_distributions.json.gz", distributions)
    result = {
        "schema": "poly_topic_semantics_v1", "primary": summary["hash10"][f"{PRIMARY_REFERENCE}/route/no_exact_duplicates"],
        "results": summary, "nuisance_checks": nuisance_summary,
        "interpretation_limits": ["Association is bank-local; experts have no globally aligned topic labels", "LDA supplies a text-only reference, not Poly's generative model", "TF-IDF and training-text analyses are secondary", "Sensitivity p-values are descriptive and not multiplicity-adjusted", "Permutations hold fixed all text-based pair masks and rerank selected route distances", "Functional weight distance is a parameter diagnostic, not an exact behavioral distance"],
        "files": {name: {"sha256": _sha(output / name), "bytes": (output / name).stat().st_size} for name in ("analysis_plan.json", "lda_topics_theta.json", "route_inputs.json", "document_inputs.json", "per_bank_statistics.json", "pair_artifacts.json.gz", "permutation_indices.json.gz", "bootstrap_indices.json.gz", "resampling_distributions.json.gz", "intervention_maps.json", "intervention_diagnostics.json")},
    }
    _write(output / "semantic_analysis.json", result)
    _figures(output, result, per_bank, intervention_diagnostics)
    return result


def _figures(output, result, per_bank, interventions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    for axis, geometry in zip(axes, ("route", "update")):
        key = f"{PRIMARY_REFERENCE}/{geometry}/no_exact_duplicates"
        values = [bank["statistics"][key]["spearman"] for bank in per_bank["hash10"]]
        axis.hist(values, bins=np.linspace(-1, 1, 21), color="#39738d", edgecolor="white")
        axis.axvline(0, color="#333333", linewidth=1)
        axis.set(title=f"Article LDA vs {geometry} geometry", xlabel="Within-bank Spearman correlation", xlim=(-1, 1))
    axes[0].set_ylabel("Number of hash10 banks")
    fig.tight_layout()
    fig.savefig(output / "primary_bank_correlations.png", dpi=180)
    plt.close(fig)
    names = ["article_lda_k8_seed42", "article_lda_k4_seed42", "article_lda_k12_seed42", "article_lda_k8_seed43", "article_tfidf"]
    if f"training_text_lda_k8_seed42/route/no_exact_duplicates" in result["results"]["hash10"]:
        names += ["training_text_lda_k8_seed42", "training_text_tfidf"]
    fig, axis = plt.subplots(figsize=(8.4, max(3.4, len(names) * 0.46)))
    for i, name in enumerate(names):
        item = result["results"]["hash10"][f"{name}/route/no_exact_duplicates"]
        value = item["mean_bank_spearman"]
        lo, hi = item["bank_bootstrap_ci95"]
        axis.errorbar(value, i, xerr=[[max(0, value-lo)], [max(0, hi-value)]], fmt="o", color="#39738d" if i else "#bd522d", capsize=3)
    axis.set_yticks(range(len(names)), [name.replace("_", " ") for name in names])
    axis.axvline(0, color="#555555", linewidth=1)
    axis.invert_yaxis()
    axis.set_xlabel("Equal-bank mean Spearman; 95% bank bootstrap interval")
    fig.tight_layout()
    fig.savefig(output / "semantic_sensitivity.png", dpi=180)
    plt.close(fig)
    if "hash10" in interventions:
        metrics = [("mean_lda_hellinger_distance", "LDA Hellinger distance"), ("mean_route_rms_distance", "Route RMS distance"), ("mean_update_frobenius_distance", "Update Frobenius distance")]
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
        for axis, (key, label) in zip(axes, metrics):
            values = [np.mean([bank[key] for bank in interventions["hash10"][mode]]) for mode in ("topic_near", "topic_far")]
            axis.bar(["Topic near", "Topic far"], values, color=["#39738d", "#bd522d"])
            axis.set_ylabel(label)
            axis.set_ylim(bottom=0)
        fig.tight_layout()
        fig.savefig(output / "intervention_distances.png", dpi=180)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=1999)
    parser.add_argument("--bootstraps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--without-training-text", action="store_true")
    args = parser.parse_args(argv)
    result = analyze_probe(args.routes, args.documents, args.output_dir, permutations=args.permutations, bootstraps=args.bootstraps, seed=args.seed, include_training_text=not args.without_training_text)
    print(json.dumps({"event": "semantic_analysis_complete", "primary": result["primary"]}), flush=True)


if __name__ == "__main__":
    main()
