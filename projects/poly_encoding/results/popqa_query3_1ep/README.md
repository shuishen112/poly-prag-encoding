# PopQA: Three Retrieved Documents per Two-Skill Poly Bank

**The query-triplet rerun did not outperform the matched local P-RAG baseline.** All 300 questions were evaluated. Parameter-only Poly scored **2.00% EM / 3.95% F1**, versus **5.00% / 9.36%** for independent document LoRAs.

## What changed

Each query's cached `p0`, `p1`, and `p2` occurrences now share one common/residual Poly bank with two latent experts. This produces **300 banks and 600 latent experts**, replacing the previous 90 hash-grouped banks and 180 experts.

The original training/evaluation functions were reused unchanged. Rank 2, alpha 32, dropout 0, seed 42, one epoch, batch size 1, common/residual LR 0.0003, router LR 0.03, AdamW weight decay 0.01, no clipping, FP32/highest matrix precision, full-sequence loss, greedy 20-token generation, and official scoring all remain fixed. Each document retains its own original rewrite and generated QA; no new joint QA or target-answer supervision was added.

Within each query triple, documents retain their previous relative passage/augmentation hash order. The router still looks up learned weights by document occurrence ID. Group assignment uses cached retrieval membership, without reading gold answers, question text, or test scores.

## Complete measured results

Scores are percentages. All local rows use the same published 300-query PopQA cache and frozen Qwen2.5-1.5B-Instruct backbone.

| Configuration | Total latent experts / adapters | Parameter-only EM | Parameter-only F1 | With retrieved text EM | With retrieved text F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent P-RAG document LoRAs | 900 | 5.00 | 9.36 | 7.00 | 20.16 |
| Previous Poly, hash groups of 10 → 2 | 180 | 2.00 | 5.10 | 8.67 | 11.67 |
| **New Poly, query triples of 3 → 2** | **600** | **2.00** | **3.95** | **4.00** | **6.10** |

Relative to the matched local P-RAG run, the new configuration loses **5.41 F1 points** in parameter-only mode and **14.06 points** with retrieved text. Poly answers 6/300 primary questions exactly, versus 15/300 for P-RAG. The paired comparison has five gains, fourteen losses, and one question correct in both.

The new result is also below the previous hash-grouped result. This does not isolate a causal grouping effect: group membership, bank size, and total adaptation capacity changed together. It does show that this requested regrouping, with the remaining settings fixed, did not resolve the degradation in this run.

## Paired uncertainty

Differences are new query-bank Poly minus local P-RAG, in percentage points. Intervals use 10,000 question-pair bootstrap replicates, seed 42.

| Mode / metric | Mean difference | Paired 95% interval |
| --- | ---: | ---: |
| Parameter-only EM | -3.00 | [-6.00, -0.33] |
| Parameter-only F1 | -5.41 | [-8.73, -2.29] |
| With retrieved text EM | -3.00 | [-6.33, +0.33] |
| With retrieved text F1 | -14.06 | [-17.74, -10.33] |

These are conditional question-resampling intervals for one seed and one trained run, rather than measurements of training-seed variability or broad model/benchmark superiority. Raw outputs and extracted answers for every question are retained.

## Adaptation storage

| Configuration | Parameters | Serialized GB |
| --- | ---: | ---: |
| Independent P-RAG | 1,586,995,200 | 6.368 |
| Previous hash-grouped Poly | 317,565,360 | 1.283 |
| New query-bank Poly | 1,058,198,400 | 4.274 |

New parameter/payload reduction versus independent P-RAG: **33.3206%**. Serialized checkpoint reduction: **32.8900%**. GB means 1,000,000,000 bytes. Counts exclude the common frozen backbone and diagnostic logs. The baseline uses safetensors plus adapter configuration files; Poly uses adapter-only PyTorch checkpoints with reconstruction metadata. No runtime or inference-speed advantage is claimed.

## Alignment and verification

The [actual configuration comparison](query3_config_comparison.json) confirms that only grouping, group size, and additional wrapper source hashes changed. All old training-source hashes remain identical.

The [full audit](query3_alignment_audit.json) passed **30 checks**, including:

- Exactly one complete `p0/p1/p2` bank per query and each occurrence used once.
- Identical original generated QA and reconstructed post-tokenization training inputs.
- Identical initial PEFT adapter, backbone/tokenizer metadata, package versions, and non-grouping training settings.
- The same **4,500 optimizer steps** and **913,315 nonpadding input tokens** per method, with zero truncation.
- Correct checkpoint identities, shapes, FP32 state, and measured parameter/byte totals.

Historical training did not persist token hashes at every optimizer step. The audit reconstructs tokenization from the unchanged official serialization and checks it against frozen source/configuration records and measured exposure.

The complete focused suite passed **76 tests**. [Test log](query3_validation_tests.log). An [independent score audit](independent_score_audit.json) rescored all **1,200 raw generations** across both modes with the pinned author's scorer, with **zero discrepancies**, and independently checked pairing, metrics, and confidence intervals.

## Reproduction boundary

This experiment retains the previous **one-epoch** setting from the supplied v1 paper text. The current official PopQA shell script instead specifies two epochs; that setting and the separate warm-up experiment were not run here. The local P-RAG F1 of 9.36% remains below the [v1 paper's 18.85% reference](https://arxiv.org/html/2501.15915v1). The reason for that reproduction gap remains unresolved. This report therefore compares measured local runs and does not claim successful reproduction or superiority over the paper.

These are query-specific banks for cached retrieval triples. They do not establish that one fixed offline document bank can serve arbitrary future queries without rebuilding banks.

## Code, evidence, and rerunning

- [Query-bank code and commands](../../POPQA.md#query-local-three-document-banks).
- [Training/grouping entrypoint](../../popqa_query_banks.py), [companion validator](../../popqa_query_validate.py).
- [Primary paired report](comparison_prag/README.md), [all 300 primary paired answers](comparison_prag/case_comparison.json).
- [Text-assisted paired report](comparison_combine/README.md), [all 300 text-assisted paired answers](comparison_combine/case_comparison.json).
- [Machine-readable summary](summary.json), [saved configuration](poly2cr/config.json), [bank membership manifest](poly2cr/dataset_manifest.json).
- [Primary predictions](poly2cr/prag_predictions.json), [text-assisted predictions](poly2cr/combine_predictions.json), [all bank training records](poly2cr/training.jsonl).
- [Frozen source snapshots](source_snapshot/) and [previous experiment/environment record](../popqa_1ep/README.md).

Weights remain on the experiment server in `/workspace/poly-prag-case-20261130/runs/popqa_reproduction/poly2cr_query3_1ep_ieee/`. The source package includes code, metadata, logs, metrics, and predictions; it excludes backbone and adapter weight files.
