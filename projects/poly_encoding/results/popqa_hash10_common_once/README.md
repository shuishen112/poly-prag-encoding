# PopQA: Common Once in the Original Hash10 Poly Banks

Per-bank common-once changes parameter-only F1 by +0.2857 percentage points versus the original hash10 Poly sum and -3.9668 points versus local P-RAG.

At the unchanged 180-expert budget, parameter-only F1 changes from 5.10% to 5.39%, and EM changes from 2.00% to 2.00%. The observed effect is limited because only 13 of the 300 questions retrieve a bank more than once. The paired intervals below quantify question-resampling uncertainty for this fixed run.

This study reuses the original 90 hash-grouped Poly banks. Each bank encodes ten document occurrences using two latent experts. It changes only how the shared common component is counted at retrieval time. Training, learned factors, routes and the original bank assignment remain fixed; no new optimizer steps are performed.

## What common once means

For a document in bank `b`, the learned update is `(Ac_b + q_d Da_b)(Bc_b + q_d Db_b)`. If a query retrieves `k_b` documents from that bank, the two inference rules are:

```text
s1_b = sum(q_d for retrieved documents in bank b)
s2_b = sum(q_d ** 2 for retrieved documents in bank b)

original per bank: k_b Ac_b Bc_b + s1_b (Ac_b Db_b + Da_b Bc_b) + s2_b Da_b Db_b
common once:           Ac_b Bc_b + s1_b (Ac_b Db_b + Da_b Bc_b) + s2_b Da_b Db_b
```

Contributions from distinct banks are summed, retaining the original `alpha / rank = 16` multiplier. Different banks have independently trained common factors, so the control retains one common update for every participating bank. It does not choose one global common factor across unrelated banks. Both cross terms and the residual-squared term remain unchanged. The backbone is evaluated once in both variants.

## Why only 13 questions can change

| Retrieved bank multiplicity | Questions | Effect of the control |
| --- | ---: | --- |
| 1 + 1 + 1: three distinct banks | 287 | Each bank already contributes its common update once; the complete prediction must remain identical. |
| 2 + 1: two documents share one bank | 13 | Only the repeated bank changes its common coefficient from two to one. |
| 3: all documents in one bank | 0 | This pattern does not occur in the original hash grouping. |

The independent audit verified exact equality of every saved prediction field, including raw generated text, for all 287 distinct-bank questions in each mode. The full 300-question original parameter-only evaluation was also replayed and reproduced exactly before running the control.

This invariance also limits what this particular control can achieve: even if all 13 eligible questions obtained F1 = 1, the unchanged 287 answers would cap parameter-only F1 at **9.2952%** and text-assisted F1 at **15.6706%**. Those optimistic bounds are below the corresponding local P-RAG scores of 9.3573% and 20.1580%. These are bounds on this inference-only intervention with these frozen outputs, not bounds on hash10 Poly after retraining or other method changes.

## Complete measured results

Scores below are percentages on the same 300 cached PopQA questions. The two hash rows share exactly the same checkpoints and capacity. The query3 row is a descriptive reference with more banks and more adaptation parameters; it does not isolate a causal grouping effect.

| Method | Banks / adaptation units | Latent experts | Parameter-only EM | Parameter-only F1 | With retrieved text EM | With retrieved text F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Independent P-RAG | 900 document LoRAs | — | 5.00 | 9.36 | 7.00 | 20.16 |
| Hash10 Poly, original sum | 90 banks | 180 | 2.00 | 5.10 | 8.67 | 11.67 |
| **Hash10 Poly, common once per bank** | 90 banks | 180 | 2.00 | 5.39 | 8.67 | 12.18 |
| Query3 Poly, common once (reference) | 300 banks | 600 | 10.33 | 15.65 | 9.67 | 19.67 |

## Paired differences

Differences are hash10 common-once minus the named baseline, in percentage points. The 95% intervals use 10,000 question-pair bootstrap replicates, seed 42. They condition on these trained checkpoints and do not measure training-seed variation or correct dependence from shared banks.

| Mode | Baseline | EM difference [95% CI] | F1 difference [95% CI] |
| --- | --- | ---: | ---: |
| Parameter-only | Original hash10 sum | +0.00 [+0.00, +0.00] | +0.29 [-0.08, +0.84] |
| Parameter-only | Local P-RAG | -3.00 [-5.67, -0.67] | -3.97 [-7.08, -0.93] |
| Parameter-only | Query3 common-once (descriptive) | -8.33 [-11.67, -5.00] | -10.26 [-13.85, -6.89] |
| With retrieved text | Original hash10 sum | +0.00 [+0.00, +0.00] | +0.51 [+0.07, +1.14] |
| With retrieved text | Local P-RAG | +1.67 [-2.33, +5.67] | -7.97 [-11.87, -3.99] |
| With retrieved text | Query3 common-once (descriptive) | -1.00 [-5.00, +3.00] | -7.49 [-11.40, -3.56] |

## All 13 questions eligible to change

A repeated bank makes a question eligible for a changed update; the generated answer can still remain identical. Each answer cell gives the official extracted answer followed by its F1 percentage. Raw text, accepted answer aliases, scores and retrieval references are preserved for every case in [affected_cases.json](affected_cases.json); [case_comparison.json](case_comparison.json) contains all 300 paired questions in both modes.

All 13 eligible parameter-only raw predictions changed: F1 increased for IDs 89, 219 and 235, decreased for ID 282, and stayed equal for the other nine. In text-assisted mode, 12 raw predictions changed; F1 increased for IDs 89, 219, 235 and 247, with no F1 decreases. No question changed exact-match correctness in either mode, so both EM scores remained unchanged.

| ID | Question | Parameter-only: original → common once | With text: original → common once |
| ---: | --- | --- | --- |
| 31 | What is Wise's occupation? | 19th-century English writer and playwright (0.00) → 19th century English writer and journalist (0.00) | Wiser (0.00) → Writter (0.00) |
| 43 | What is Sarah Dawn Finer's occupation? | 2014-2015 (0.00) → Sarah Dawn Finer is an actress (0.00) | Sarah Dawn Finer's occupation is singing (0.00) → Sarah Dawn Finer's occupation is a Swedish singer (0.00) |
| 46 | What is Michael Arad's occupation? | 1968-04-25 (0.00) → 1985-2004 Israeli ambassador to the United States (0.00) | Architect (100.00) → Architect (100.00) |
| 81 | What is Valgerður Bjarnadóttir's occupation? | 1985–2004 (0.00) → 1986–2005 (0.00) | Valgerður Bjarnadóttir (0.00) → Valgerður Bjarnadóttir (0.00) |
| 89 | What is C. E. Webber's occupation? | 19th-century British television writer and playwright (28.57) → 19th-century British playwright and novelist (33.33) | C (0.00) → Television Writer and Playwright (40.00) |
| 108 | What is Karol Życzkowski's occupation? | 1947-2015 (0.00) → 1960-2015 (0.00) | 1960–present (0.00) → 1960–present (0.00) |
| 177 | What is Giora Godik's occupation? | Composer (0.00) → Film producer and director (0.00) | (empty) (0.00) → (empty) (0.00) |
| 199 | What is Hate Man's occupation? | 1 (0.00) → 103rd Air Rescue Sqn (0.00) | 1 (0.00) → 1 (0.00) |
| 219 | What is Carolyn Eisele's occupation? | 18th Earl Spencer (0.00) → 19th-century mathematician and historian of mathematics (28.57) | 18-year-old truck driver (0.00) → 18th century mathematician and historian of mathematics (25.00) |
| 235 | What is Beth Hart's occupation? | 1980s (0.00) → 1960s singer-songwriter (66.67) | 1980s (0.00) → Singer (66.67) |
| 247 | What is Robert Voisey's occupation? | 1 (0.00) → 12 (0.00) | 1 (0.00) → Composer and producer of electroacoustic and chamber music (22.22) |
| 282 | What is Tharman Shanmugaratnam's occupation? | Singaporean politician; Singapore's Prime Minister and Coordinating Minister for Economic and Social Policies (14.29) → 1st Deputy Prime Minister of Singapore (0.00) | 1st President of Singapore's Monetary Authority of Singapore (MAS) (0.00) → Deputy Prime Minister and Coordinating Minister for Economic and Social Policies (0.00) |
| 287 | What is Min's occupation? | 1st Minister of Health (0.00) → 19-year-old student (0.00) | 1st Class (0.00) → 40-year-old (0.00) |

## Capacity and fixed settings

| Method | Adaptation parameters | Serialized adaptation bytes |
| --- | ---: | ---: |
| Independent P-RAG | 1,586,995,200 | 6,367,955,400 |
| Hash10 Poly, either merge | 317,565,360 | 1,282,555,170 |
| Query3 Poly reference | 1,058,198,400 | 4,273,532,700 |

The frozen backbone is excluded. No adapter parameters or checkpoint bytes are added by the common-once rule. The original hash grouping uses 180 latent experts; the query3 reference uses 600, and its parameter count is approximately 3.33 times larger. Group membership and capacity therefore change together between those references.

All hash10 settings are inherited from the original run: 300 questions, 900 retrieved document occurrences, rank 2, alpha 32, dropout 0, seed 42, one epoch, batch size 1, common/residual learning rate 0.0003, router learning rate 0.03, AdamW weight decay 0.01, no gradient clipping, FP32 with highest matrix precision, official prompts, greedy generation limited to 20 tokens, and the pinned official answer extraction/scoring. Routing remains a learned per-document-instance-ID lookup. The control does not retrain the router or use query text to choose expert weights.

## Verification and provenance

- The original parameter-only merge was replayed on all 300 questions. Every raw generation, extracted answer, retrieval and score matched the saved original rows. [Replay check](original_sum_replay/replay_check.json).
- SHA256 inventories of all 90 checkpoints plus the training configuration, dataset manifest and training log were identical before and after the control. [Before](checkpoint_inventory_before.json), [after](checkpoint_inventory_after.json), [verification](verification.json).
- Both saved evaluation configurations equal the historical hash10 training configuration. Inference-only changes and helper hashes are recorded separately in [ablation.json](ablation.json).
- All 287 questions retrieving three distinct banks retained their complete prediction rows in both modes. [Runtime invariance check](retrieval_invariance.json).
- The [independent audit](independent_score_audit.json) rescored 2,700 raw generations through the pinned author's scorer with zero discrepancies, independently recomputed all paired comparisons, and checked retrievals against the historical bank manifest. The local audit compares remotely generated checkpoint inventories; it does not independently reread remote weight files.
- [Math validation log](math_tests.log), [console log](console.log), and [source snapshots](source_snapshot/) are retained with the text evidence. Checkpoint weights remain on the experiment server.

## Run the control

From the repository root, reuse the completed original hash10 run:

```bash
python -m projects.poly_encoding.popqa_hash10_common_once \
  --official-root work/prag_popqa/official \
  --run runs/popqa_reproduction/poly2cr_1ep_ieee \
  --init-adapter runs/popqa_reproduction/official/offline/qwen2.5-1.5b-instruct/rank=2_alpha=32/base_weight \
  --output-dir runs/popqa_reproduction/poly2cr_hash10_common_once
```

Use a new or empty output directory. Set `--run` to the actual frozen hash10 checkpoint directory; the runner verifies the saved source hashes, group size, bank count and protocol. It first replays the original primary evaluation, then runs common-once in both modes, checks the distinct-bank invariance, and hashes the original files again.

## Interpretation boundary

This experiment isolates per-bank counting of the pure common term at inference for one fixed hash10 checkpoint set. Since only 13 queries retrieve a bank more than once, it tests a substantially smaller affected subset than the query3 control, where all three retrieved documents always share one bank. It does not test averaging independent common factors across banks, retraining with a merge-aware objective, other coefficient values, different routing learning rates or arbitrary future retrieval sets.

The local one-epoch P-RAG run remains below the v1 paper's previously recorded 18.85% parameter-only F1 reference; the paper result has not been reproduced. Comparisons with the local baseline must therefore be distinguished from reproducing or surpassing the paper.

## Evidence and code

- [Machine-readable summary](summary.json), [all paired cases](case_comparison.json), and [all 13 eligible cases](affected_cases.json).
- [Parameter-only predictions](common_once/prag_predictions.json) and [metrics](common_once/prag_metrics.json).
- [Text-assisted predictions](common_once/combine_predictions.json) and [metrics](common_once/combine_metrics.json).
- [Hash10 control entrypoint](../../popqa_hash10_common_once.py) and [shared common-once formula](../../popqa_common_once.py).
- [Original hash10 experiment](../popqa_1ep/README.md) and [query3 common-once reference](../popqa_common_once/README.md).
