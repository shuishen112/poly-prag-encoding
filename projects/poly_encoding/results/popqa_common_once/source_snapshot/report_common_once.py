"""Package the frozen-checkpoint merge ablation after independent scoring."""

import hashlib
import json
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "outputs/poly-prag-encoding"
sys.path.insert(0, str(REPO))
from projects.poly_encoding.popqa_compare import compare_predictions

RESULTS = REPO / "projects/poly_encoding/results"
OUT = RESULTS / "popqa_common_once"


def load(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def percent(x):
    return f"{100*x:.2f}"


def main():
    verification = load(OUT / "verification.json")
    independent = load(OUT / "independent_score_audit.json")
    assert verification["passed"] and independent["passed"]
    assert len(independent["methods"]) == 2
    before = load(OUT / "checkpoint_inventory_before.json")
    after = load(OUT / "checkpoint_inventory_after.json")
    assert before == after and len(before) == 303
    config = load(OUT / "common_once/config.json")
    previous_config = load(RESULTS / "popqa_query3_1ep/poly2cr/config.json")
    assert config == previous_config
    summary = dict(
        status="complete", questions=300, passage_occurrences=900,
        banks=300, latent_experts_per_bank=2, total_latent_experts=600,
        training_steps_added=0, merge_change="Pure common coefficient 3 -> 1 per query bank",
        formulas=load(OUT / "ablation.json"), methods={},
        checkpoint_inventory_files=len(before), checkpoint_and_training_metadata_unchanged=True,
        original_primary_replay_exact=True, independent_audit_passed=True,
        independently_rescored_generations=independent["total_independently_rescored_generations"],
        paper_score_reproduced=False,
    )
    paired = {}
    for mode in ("prag", "combine"):
        paths = dict(
            original_sum=RESULTS / f"popqa_query3_1ep/poly2cr/{mode}_predictions.json",
            common_once=OUT / f"common_once/{mode}_predictions.json",
            local_prag=RESULTS / f"popqa_1ep/official/{mode}/predict.json",
        )
        rows = {key: load(path) for key, path in paths.items()}
        entry = dict(metrics={}, comparisons={}, input_sha256={
            key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()
        })
        for key, values in rows.items():
            entry["metrics"][key] = {metric: sum(float(r[metric]) for r in values)/300 for metric in ("em", "f1")}
        for baseline in ("original_sum", "local_prag"):
            stats, _ = compare_predictions(rows[baseline], rows["common_once"])
            audited = independent["methods"][mode]["versus_original_sum" if baseline == "original_sum" else "versus_official"]
            for metric in ("em", "f1"):
                delta = stats["delta_poly_minus_official"][metric]
                reference = audited["delta_right_minus_left"][metric]
                assert abs(delta["mean"] - reference["mean"]) < 1e-14
                assert all(abs(a-b) < 1e-14 for a,b in zip(delta["paired_bootstrap_95_ci"], reference["paired_bootstrap_95_ci"]))
            entry["comparisons"][baseline] = {
                "baseline": baseline, "treatment": "common_once", "n": 300,
                "delta_common_once_minus_baseline": {
                    metric: {key: value for key, value in stats["delta_poly_minus_official"][metric].items() if key != "interpretation"}
                    for metric in ("em", "f1")
                },
                "exact_match_disagreements": audited["exact_match_disagreements"],
                "bootstrap": stats["bootstrap"],
            }
        summary["methods"][mode] = entry
        paired[mode] = [dict(
            test_id=i, question=rows["common_once"][i]["question"],
            answer=rows["common_once"][i]["answer"],
            retrieval=rows["common_once"][i]["retrieval"],
            **{key: {field: values[i][field] for field in ("text", "eval_predict", "em", "f1")} for key, values in rows.items()},
            delta_f1_common_once_minus_original_sum=float(rows["common_once"][i]["f1"])-float(rows["original_sum"][i]["f1"]),
        ) for i in range(300)]
    metrics = load(OUT / "common_once/prag_metrics.json")
    summary["adaptation_storage"] = dict(parameters=metrics["trainable_parameters"], checkpoint_bytes=metrics["checkpoint_bytes"], changed=False, excludes_frozen_backbone=True)
    prag_delta = summary["methods"]["prag"]["comparisons"]["original_sum"]["delta_common_once_minus_baseline"]["f1"]["percentage_points"]
    baseline_delta = summary["methods"]["prag"]["comparisons"]["local_prag"]["delta_common_once_minus_baseline"]["f1"]["percentage_points"]
    summary["conclusion"] = f"The common-once control changes primary F1 by {prag_delta:+.4f} percentage points versus the original Poly sum and {baseline_delta:+.4f} points versus local P-RAG."
    summary["interpretation"] = "Counting the common term three times substantially degraded this fixed Poly model in both evaluation modes. Counting it once exceeds the matched local P-RAG baseline in parameter-only QA; text-assisted F1 remains slightly lower, with a paired interval spanning zero. This does not reproduce or exceed the paper's published parameter-only reference."
    write(OUT / "summary.json", summary)
    write(OUT / "case_comparison.json", paired)
    rows = [
        "# PopQA: Add the Shared Common Update Once",
        "",
        summary["conclusion"],
        "",
        "This is an inference-only control using the completed query-triplet common/residual Poly checkpoints. It tests whether counting the shared component three times explains the poor retrieval-time results. All 300 questions are evaluated in each mode; no new optimizer steps are performed.",
        "",
        "## Formula checked",
        "",
        "For document route `q_d`, the learned update is `(Ac + q_d Da)(Bc + q_d Db)`. The previous implementation exactly summed the three document updates, so the pure common component was indeed counted three times:",
        "",
        "```text",
        "s1 = sum(q_d); s2 = sum(q_d ** 2)",
        "original sum: 3 Ac Bc + s1 (Ac Db + Da Bc) + s2 Da Db",
        "common once:   Ac Bc + s1 (Ac Db + Da Bc) + s2 Da Db",
        "```",
        "",
        "Both expressions retain the original `alpha / rank = 16` multiplier. Only the coefficient of `Ac Bc` changes. The backbone is evaluated once in both variants. Cross terms, residual-squared terms, factors, and learned document routes are unchanged. The old expression correctly implements a literal sum of document adapters; the control instead treats the common component as one bank-level update. It does not average the three complete adapters or their routes. If retrieval spans several banks, the control adds the common update once per distinct bank.",
        "",
        "## Complete measured results",
        "",
        "Scores are percentages. Both Poly rows use the exact same 300 banks, two latent experts per bank, and 600 total experts. The P-RAG row reuses the matched local independent-adapter run.",
        "",
        "| Method | Parameter-only EM | Parameter-only F1 | With retrieved text EM | With retrieved text F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, name in (("local_prag", "Independent P-RAG"), ("original_sum", "Poly, common counted three times"), ("common_once", "**Poly, common counted once**")):
        values = [summary["methods"][mode]["metrics"][key][metric] for mode in ("prag", "combine") for metric in ("em", "f1")]
        rows.append(f"| {name} | " + " | ".join(percent(x) for x in values) + " |")
    rows += ["", summary["interpretation"], "", "Parameter-only exact answers increase from **6/300** with the original Poly sum to **31/300** with common-once, versus **15/300** for local P-RAG. Relative to the original Poly sum, common-once gains 28 exact answers and loses three. Relative to P-RAG, it gains 25 and loses nine. These counts retain every paired question rather than selecting only improved examples.", "", "## Paired differences", "", "Differences below are common-once minus the named baseline, in percentage points. Intervals use 10,000 question-pair bootstrap replicates, seed 42.", "", "| Mode | Baseline | EM difference [95% CI] | F1 difference [95% CI] |", "| --- | --- | ---: | ---: |"]
    for mode, name in (("prag", "Parameter-only"), ("combine", "With retrieved text")):
        for baseline, label in (("original_sum", "Original Poly sum"), ("local_prag", "Local P-RAG")):
            ds = summary["methods"][mode]["comparisons"][baseline]["delta_common_once_minus_baseline"]
            cells = []
            for metric in ("em", "f1"):
                d = ds[metric]; lo,hi = d["paired_bootstrap_95_ci_percentage_points"]
                cells.append(f"{d['percentage_points']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            rows.append(f"| {name} | {label} | " + " | ".join(cells) + " |")
    rows += [
        "",
        "The intervals condition on this single trained checkpoint set. They do not measure training-seed variation. Per-question gains, losses, raw generations, and extracted answers for all methods are available in [case_comparison.json](case_comparison.json).",
        "",
        "## What remained fixed",
        "",
        "The control reuses every trained factor and router tensor. The original run used rank 2, alpha 32, dropout 0, seed 42, one epoch, batch size 1, common/residual LR 0.0003, router LR 0.03, AdamW weight decay 0.01, and no clipping. This experiment changes none of those training decisions. The same backbone, FP32/highest matrix precision, cached retrievals and augmentation, official prompts, greedy 20-token generation, and official answer extraction/scoring are retained. The bank assignment remains one cached query's three document occurrences per bank; routing remains learned document-instance-ID lookup.",
        "",
        f"Both Poly variants retain **{metrics['trainable_parameters']:,} adaptation parameters** and **{metrics['checkpoint_bytes']:,} serialized checkpoint bytes** (about 4.274 GB, excluding the backbone). The common-once control has no additional adapter parameters. All checkpoint weights remain on the experiment server; this source package contains text evidence only.",
        "",
        "## Verification",
        "",
        "- First, the original merge was rerun on all 300 parameter-only questions. Every raw generation, extracted answer, retrieval reference, and score matched the saved original results. [Replay check](original_sum_replay/replay_check.json).",
        "- All 300 adapter checkpoint contents plus the training configuration, dataset manifest, and training log were SHA256-hashed before and after the control; all 303 files were unchanged. [Before](checkpoint_inventory_before.json), [after](checkpoint_inventory_after.json), [verification](verification.json).",
        "- Both evaluation configurations equal the previous saved training configuration. Existing training/evaluation source hashes are also checked at runtime. The changed inference semantics and new module hash are recorded separately in [ablation.json](ablation.json).",
        "- **84 tests passed**, including eight new checks for the dense formula, unchanged cross/residual terms and scaling, one common update per bank, unchanged tensors/routes, and restoration after exceptions. [Test log](validation_tests.log).",
        f"- An [independent score audit](independent_score_audit.json) executed the pinned author's scorer on **{independent['total_independently_rescored_generations']:,} raw generations**, including the replay and previous baselines, with zero scoring discrepancies. An independent implementation also matched all four paired comparisons and bootstrap intervals.",
        "",
        "## Run the control",
        "",
        "From the repository root, after completing the query-bank run described in [POPQA.md](../../POPQA.md#query-local-three-document-banks):",
        "",
        "```bash",
        "python -m projects.poly_encoding.popqa_common_once \\",
        "  --official-root work/prag_popqa/official \\",
        "  --run runs/popqa_reproduction/poly2cr_query3_1ep_ieee \\",
        "  --init-adapter runs/popqa_reproduction/official/offline/qwen2.5-1.5b-instruct/rank=2_alpha=32/base_weight \\",
        "  --output-dir runs/popqa_reproduction/poly2cr_query3_common_once",
        "```",
        "",
        "Use a new/empty output directory. The entrypoint verifies the original source hashes and checkpoint metadata, replays the original primary evaluation, runs common-once in both modes, and checks original files again. The evaluator's saved `config.json` remains the training configuration; consult the parent `ablation.json` for the changed inference formula.",
        "",
        "## Interpretation boundary",
        "",
        "This control isolates the pure common-term coefficient at inference for one fixed trained model. It does not test retraining under a different merge-aware objective, other coefficient values, different router learning rates, or other bank assignments. The measured result alone does not identify a complete explanation of the remaining model differences.",
        "",
        "The local one-epoch P-RAG baseline still does not reproduce the v1 paper's previously recorded 18.85% F1 reference; the current upstream two-epoch shell configuration remains a separate untested setting. Any advantage over the local baseline must therefore be distinguished from reproducing or surpassing the paper. These query-specific cached banks also do not establish deployment to arbitrary future retrieval sets.",
        "",
        "## Evidence and code",
        "",
        "- [Machine-readable summary](summary.json) and [all paired cases](case_comparison.json).",
        "- [Primary predictions](common_once/prag_predictions.json) and [metrics](common_once/prag_metrics.json).",
        "- [Text-assisted predictions](common_once/combine_predictions.json) and [metrics](common_once/combine_metrics.json).",
        "- [Ablation entrypoint](../../popqa_common_once.py), [tests](../../tests/test_popqa_common_once.py), and [source snapshots](source_snapshot/).",
        "- [Original query-bank experiment](../popqa_query3_1ep/README.md) and [P-RAG reproduction/environment record](../popqa_1ep/README.md).",
        "- [Complete console log](console.log).",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(rows))
    snapshot = OUT / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    for path in (RESULTS / "popqa_query3_1ep/source_snapshot").glob("*.py"):
        shutil.copy2(path, snapshot / path.name)
    for name in ("popqa_common_once.py", "tests/test_popqa_common_once.py"):
        shutil.copy2(REPO / "projects/poly_encoding" / name, snapshot / Path(name).name)
    shutil.copy2(Path(__file__), snapshot / Path(__file__).name)
    shutil.copy2(Path(__file__).with_name("audit_common_once.py"), snapshot / "audit_common_once.py")
    print(summary["conclusion"])
    for mode, data in summary["methods"].items():
        print(mode, json.dumps(data["metrics"]))


if __name__ == "__main__":
    main()
