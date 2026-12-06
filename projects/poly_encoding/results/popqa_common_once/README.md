# PopQA: Add the Shared Common Update Once

The common-once control changes primary F1 by +11.7019 percentage points versus the original Poly sum and +6.2937 points versus local P-RAG.

This is an inference-only control using the completed query-triplet common/residual Poly checkpoints. It tests whether counting the shared component three times explains the poor retrieval-time results. All 300 questions are evaluated in each mode; no new optimizer steps are performed.

## Formula checked

For document route `q_d`, the learned update is `(Ac + q_d Da)(Bc + q_d Db)`. The previous implementation exactly summed the three document updates, so the pure common component was indeed counted three times:

```text
s1 = sum(q_d); s2 = sum(q_d ** 2)
original sum: 3 Ac Bc + s1 (Ac Db + Da Bc) + s2 Da Db
common once:   Ac Bc + s1 (Ac Db + Da Bc) + s2 Da Db
```

Both expressions retain the original `alpha / rank = 16` multiplier. Only the coefficient of `Ac Bc` changes. The backbone is evaluated once in both variants. Cross terms, residual-squared terms, factors, and learned document routes are unchanged. The old expression correctly implements a literal sum of document adapters; the control instead treats the common component as one bank-level update. It does not average the three complete adapters or their routes. If retrieval spans several banks, the control adds the common update once per distinct bank.

## Complete measured results

Scores are percentages. Both Poly rows use the exact same 300 banks, two latent experts per bank, and 600 total experts. The P-RAG row reuses the matched local independent-adapter run.

| Method | Parameter-only EM | Parameter-only F1 | With retrieved text EM | With retrieved text F1 |
| --- | ---: | ---: | ---: | ---: |
| Independent P-RAG | 5.00 | 9.36 | 7.00 | 20.16 |
| Poly, common counted three times | 2.00 | 3.95 | 4.00 | 6.10 |
| **Poly, common counted once** | 10.33 | 15.65 | 9.67 | 19.67 |

Counting the common term three times substantially degraded this fixed Poly model in both evaluation modes. Counting it once exceeds the matched local P-RAG baseline in parameter-only QA; text-assisted F1 remains slightly lower, with a paired interval spanning zero. This does not reproduce or exceed the paper's published parameter-only reference.

Parameter-only exact answers increase from **6/300** with the original Poly sum to **31/300** with common-once, versus **15/300** for local P-RAG. Relative to the original Poly sum, common-once gains 28 exact answers and loses three. Relative to P-RAG, it gains 25 and loses nine. These counts retain every paired question rather than selecting only improved examples.

## Paired differences

Differences below are common-once minus the named baseline, in percentage points. Intervals use 10,000 question-pair bootstrap replicates, seed 42.

| Mode | Baseline | EM difference [95% CI] | F1 difference [95% CI] |
| --- | --- | ---: | ---: |
| Parameter-only | Original Poly sum | +8.33 [+5.00, +12.00] | +11.70 [+8.13, +15.47] |
| Parameter-only | Local P-RAG | +5.33 [+1.67, +9.00] | +6.29 [+2.49, +10.16] |
| With retrieved text | Original Poly sum | +5.67 [+2.33, +9.00] | +13.57 [+10.05, +17.18] |
| With retrieved text | Local P-RAG | +2.67 [-0.01, +5.67] | -0.48 [-3.45, +2.53] |

The intervals condition on this single trained checkpoint set. They do not measure training-seed variation. Per-question gains, losses, raw generations, and extracted answers for all methods are available in [case_comparison.json](case_comparison.json).

## What remained fixed

The control reuses every trained factor and router tensor. The original run used rank 2, alpha 32, dropout 0, seed 42, one epoch, batch size 1, common/residual LR 0.0003, router LR 0.03, AdamW weight decay 0.01, and no clipping. This experiment changes none of those training decisions. The same backbone, FP32/highest matrix precision, cached retrievals and augmentation, official prompts, greedy 20-token generation, and official answer extraction/scoring are retained. The bank assignment remains one cached query's three document occurrences per bank; routing remains learned document-instance-ID lookup.

Both Poly variants retain **1,058,198,400 adaptation parameters** and **4,273,532,700 serialized checkpoint bytes** (about 4.274 GB, excluding the backbone). The common-once control has no additional adapter parameters. All checkpoint weights remain on the experiment server; this source package contains text evidence only.

## Verification

- First, the original merge was rerun on all 300 parameter-only questions. Every raw generation, extracted answer, retrieval reference, and score matched the saved original results. [Replay check](original_sum_replay/replay_check.json).
- All 300 adapter checkpoint contents plus the training configuration, dataset manifest, and training log were SHA256-hashed before and after the control; all 303 files were unchanged. [Before](checkpoint_inventory_before.json), [after](checkpoint_inventory_after.json), [verification](verification.json).
- Both evaluation configurations equal the previous saved training configuration. Existing training/evaluation source hashes are also checked at runtime. The changed inference semantics and new module hash are recorded separately in [ablation.json](ablation.json).
- **84 tests passed**, including eight new checks for the dense formula, unchanged cross/residual terms and scaling, one common update per bank, unchanged tensors/routes, and restoration after exceptions. [Test log](validation_tests.log).
- An [independent score audit](independent_score_audit.json) executed the pinned author's scorer on **2,100 raw generations**, including the replay and previous baselines, with zero scoring discrepancies. An independent implementation also matched all four paired comparisons and bootstrap intervals.

## Run the control

From the repository root, after completing the query-bank run described in [POPQA.md](../../POPQA.md#query-local-three-document-banks):

```bash
python -m projects.poly_encoding.popqa_common_once \
  --official-root work/prag_popqa/official \
  --run runs/popqa_reproduction/poly2cr_query3_1ep_ieee \
  --init-adapter runs/popqa_reproduction/official/offline/qwen2.5-1.5b-instruct/rank=2_alpha=32/base_weight \
  --output-dir runs/popqa_reproduction/poly2cr_query3_common_once
```

Use a new/empty output directory. The entrypoint verifies the original source hashes and checkpoint metadata, replays the original primary evaluation, runs common-once in both modes, and checks original files again. The evaluator's saved `config.json` remains the training configuration; consult the parent `ablation.json` for the changed inference formula.

## Interpretation boundary

This control isolates the pure common-term coefficient at inference for one fixed trained model. It does not test retraining under a different merge-aware objective, other coefficient values, different router learning rates, or other bank assignments. The measured result alone does not identify a complete explanation of the remaining model differences.

The local one-epoch P-RAG baseline still does not reproduce the v1 paper's previously recorded 18.85% F1 reference; the current upstream two-epoch shell configuration remains a separate untested setting. Any advantage over the local baseline must therefore be distinguished from reproducing or surpassing the paper. These query-specific cached banks also do not establish deployment to arbitrary future retrieval sets.

## Evidence and code

- [Machine-readable summary](summary.json) and [all paired cases](case_comparison.json).
- [Primary predictions](common_once/prag_predictions.json) and [metrics](common_once/prag_metrics.json).
- [Text-assisted predictions](common_once/combine_predictions.json) and [metrics](common_once/combine_metrics.json).
- [Ablation entrypoint](../../popqa_common_once.py), [tests](../../tests/test_popqa_common_once.py), and [source snapshots](source_snapshot/).
- [Original query-bank experiment](../popqa_query3_1ep/README.md) and [P-RAG reproduction/environment record](../popqa_1ep/README.md).
- [Complete console log](console.log).
