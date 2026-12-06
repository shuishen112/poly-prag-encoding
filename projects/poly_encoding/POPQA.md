# Qwen2.5-1.5B PopQA Reproduction

This experiment runs the author's P-RAG implementation and compares it with grouped **common/residual Poly-2** on the same published PopQA data. It extends the ten-document case study to 300 real questions and their 900 retrieved passage occurrences.

The official P-RAG repository is an external dependency. This project calls its prompt construction, training-row construction, padding/truncation, decoding, answer extraction, and scoring directly. No copy of the author's implementation is vendored here.

## Protocol

| Setting | Independent P-RAG | Common/residual Poly |
| --- | --- | --- |
| Backbone | Qwen2.5-1.5B-Instruct, FP32 | Same local backbone files and dtype |
| FP32 matrix precision | PyTorch default `highest` | Explicit `highest` after MTTL imports; TF32 disabled |
| Evaluation | All 300 cached PopQA questions | Same questions and answer aliases |
| Retrieved documents | Three cached passage occurrences per question | Same occurrences, in the same order |
| Document augmentation | Published Qwen rewrites and generated QA | Identical augmentation |
| Training rows | Author's five sequences per passage | Same token sequences |
| Training length | Author's padding/truncation to 3,000 tokens | Same |
| Epochs / batch size | 1 / 1 | 1 / 1 |
| LoRA rank / alpha / dropout | 2 / 32 / 0 | 2 / 32 / 0 |
| Adapted layers | FFN gate, up, and down projections | Same |
| Common initialization | Shared random PEFT `base_weight` | Common factors copied from that exact checkpoint |
| Optimizer | AdamW, LR 0.0003, weight decay 0.01 | Same for common and residual factors |
| Gradient clipping | None | None |
| Router | Independent adapter selection | Normalized-sigmoid document routes, LR 0.03 |
| Inference | Exact sum of retrieved document updates | Exact sum of their Poly-generated updates |
| Decoding | Greedy, 20 new tokens, no CoT | Same |
| QA scoring | Author's extracted-answer EM/F1 | Same evaluator |

The primary run follows **one epoch in the v1 paper text**. The current official PopQA shell script uses two epochs and defaults to `combine`. Those are different settings. Here `prag` is the primary parameter-only comparison, and `combine` is evaluated separately with passage text supplied to both methods.

The server experiment uses Transformers 4.44.2 and PEFT 0.13.2, matching the published requirements. Its Blackwell GPU requires a newer CUDA/PyTorch stack, so PyTorch is 2.14.1+cu130 rather than the old version in the author's requirements. This is a protocol reproduction on different hardware/software, rather than a promise of bitwise identity to the published run.

## Prepare the external code and data

From this repository's root:

```bash
git clone https://github.com/oneal2000/PRAG.git work/prag_popqa/official
git -C work/prag_popqa/official checkout 43d7e143383040cbe16f800cd2139575f154184b
tar -xzf work/prag_popqa/official/data_aug.tar.gz \
  -C work/prag_popqa/official \
  data_aug/popqa/qwen2.5-1.5b-instruct/total.json
```

Use a Linux/CUDA environment with this repository's dependencies, GPU-compatible PyTorch, Transformers 4.44.2, and PEFT 0.13.2. The model argument below is a local Hugging Face model directory; download `Qwen/Qwen2.5-1.5B-Instruct` there before running. Both methods must use the same weights and tokenizer revision.

Published data audit:

- 300 questions, 900 passage occurrences, 891 unique passage texts, and 898 distinct augmentations.
- Dataset SHA256: `9c2960e46bafef08bb8f60ce38f297e935c2ed7fe137fb1f24097a07a7e04dd8`.
- Three empty generated answers and one empty generated full answer are retained exactly as published.

The cached passages are reused verbatim. Rebuilding a new BM25 index or regenerating augmentations would introduce additional differences. Adapters retain occurrence IDs because repeated passage text can have different generated QA.

## Run the original P-RAG baseline

```bash
python -m projects.poly_encoding.popqa_official \
  --official-root work/prag_popqa/official \
  --model-path models/Qwen2.5-1.5B-Instruct \
  --offline-root runs/popqa_reproduction/official \
  --output-dir runs/popqa_reproduction/official_1ep \
  --sample 300 --epochs 1 --action all \
  --official-commit 43d7e143383040cbe16f800cd2139575f154184b
```

The wrapper creates and unloads the initial adapter before invoking the author's encoder. This avoids the upstream first-run path nesting a PEFT wrapper. Training and inference then call the unmodified official functions. Completed document adapters are skipped by the official encoder on restart.

The initial checkpoint is written to:

```text
runs/popqa_reproduction/official/offline/
  qwen2.5-1.5b-instruct/rank=2_alpha=32/base_weight/
```

Predictions and scores are under:

```text
runs/popqa_reproduction/official/output/qwen2.5-1.5b-instruct/
  rank=2_alpha=32/popqa/lr=0.0003_epoch=1_direct/
  aug_model=qwen2.5-1.5b-instruct/prag/total/
```

To evaluate the same trained adapters with retrieved text, repeat the wrapper command with `--action inference --inference-method combine` and a separate `--output-dir` for its logs.

## Train and evaluate Poly

```bash
python -m projects.poly_encoding.popqa_study \
  --official-root work/prag_popqa/official \
  --model models/Qwen2.5-1.5B-Instruct \
  --init-adapter runs/popqa_reproduction/official/offline/qwen2.5-1.5b-instruct/rank=2_alpha=32/base_weight \
  --output-dir runs/popqa_reproduction/poly2cr_1ep_ieee \
  --sample 300 --epochs 1 --router-lr 0.03 --phase train

python -m projects.poly_encoding.popqa_evaluate \
  --official-root work/prag_popqa/official \
  --model models/Qwen2.5-1.5B-Instruct \
  --init-adapter runs/popqa_reproduction/official/offline/qwen2.5-1.5b-instruct/rank=2_alpha=32/base_weight \
  --output-dir runs/popqa_reproduction/poly2cr_1ep_ieee \
  --sample 300 --epochs 1 --router-lr 0.03 \
  --inference-methods prag combine
```

Passage and augmentation hashes determine groups of ten occurrences, producing 90 two-skill banks. Grouping uses no benchmark questions, target answers, or evaluation scores. Each occurrence receives the same five training sequences and one epoch as the independent baseline. The router LR of 0.03 was selected in the earlier synthetic case study; it is fixed before inspecting PopQA results.

For engineering checks, `--phase train --limit-groups 1` trains only the first bank without changing the full-data grouping. Rerunning training without the limit resumes complete banks after verifying the training protocol hash. The separate `popqa_evaluate` entrypoint reuses the saved banks. A reduced `--sample` changes the experiment and must have a separate output directory.

Use the two entrypoints above: the author's predictor supplies positional `input_ids`, whereas MTTL's generation decorator accepts keyword arguments. `popqa_evaluate` temporarily translates that single argument into its keyword equivalent. The shim preserves tensors, prompts, decoding, and scoring, and restores the original method afterward. Its tests verify identical generated token IDs. This separation also preserves the recorded training-source hashes of completed checkpoints.

Outputs include:

```text
poly2cr_1ep_ieee/
├── config.json
├── dataset_manifest.json
├── training.jsonl
├── banks/bank_000/{adapter.pt,metrics.json,initialization.json}
├── ...
├── prag_predictions.json
├── prag_metrics.json
├── combine_predictions.json
└── combine_metrics.json
```

## Query-local three-document banks

The query-local variant keeps each cached query's three retrieved passage occurrences in the same bank, with two latent experts. All 300 questions therefore use **300 banks and 600 experts**. Including router parameters, this uses **1,058,198,400 adaptation parameters**, about **33.32% fewer** than the 900 independent adapters. The earlier hash-grouped 10-to-2 experiment used 180 experts and a different compression budget.

The [completed rerun and all paired results](results/popqa_query3_1ep/README.md) show parameter-only F1 of **3.95%**, versus **9.36%** for the matched local P-RAG baseline. The regrouping did not produce an F1 improvement under these unchanged settings.

```bash
python -m projects.poly_encoding.popqa_query_banks \
  --official-root work/prag_popqa/official \
  --model models/Qwen2.5-1.5B-Instruct \
  --init-adapter runs/popqa_reproduction/official/offline/qwen2.5-1.5b-instruct/rank=2_alpha=32/base_weight \
  --output-dir runs/popqa_reproduction/poly2cr_query3_1ep_ieee \
  --sample 300 --epochs 1 --router-lr 0.03 \
  --inference-methods prag combine
```

This entrypoint reuses the previous training and evaluation functions unchanged and includes the generation-argument compatibility shim. Each triple retains the previous relative passage/augmentation hash order during training; the document-generated QA sequences, optimizer, initialization, seed, FP32 precision, and decoding stay fixed. Group membership follows cached query retrievals, without consulting gold answers, question text, or evaluation scores. Routing remains a learned document-instance-ID lookup.

These are query-specific banks for the published cached retrieval sets. They do not establish that a fixed offline document bank can serve arbitrary future queries without rebuilding banks. A difference from the earlier hash-grouped result reflects both grouping and capacity, rather than an isolated semantic-grouping effect.

To audit a completed run against the previous experiment:

```bash
python -m projects.poly_encoding.popqa_query_validate \
  --official-root work/prag_popqa/official \
  --official-offline-root runs/popqa_reproduction/official \
  --poly-run runs/popqa_reproduction/poly2cr_query3_1ep_ieee \
  --previous-poly-run runs/popqa_reproduction/poly2cr_1ep_ieee \
  --init-adapter runs/popqa_reproduction/official/offline/qwen2.5-1.5b-instruct/rank=2_alpha=32/base_weight \
  --output runs/popqa_reproduction/query3_alignment_audit.json
```

## Exact retrieval-time merge

For a document route `q`, the adapter is `(Ac + q Da)(Bc + q Db)`. Summing several documents requires both the first and second moments of their routes:

```text
s1 = sum(q_d)
s2 = sum(q_d ** 2)
sum_d W_d = k Ac Bc + s1 (Ac Db + Da Bc) + s2 Da Db
```

[`retrieved_poly.py`](retrieved_poly.py) computes this exact sum inside each bank and adds contributions across banks, retaining the original `alpha / rank` scale. Averaging routes would lose the residual-squared term and produce a different update.

## Common-once inference control

When all three retrieved documents share a bank, the exact document sum contains `3 Ac Bc`. The [common-once control](popqa_common_once.py) replaces that term with `Ac Bc`, preserving `s1 (Ac Db + Da Bc)`, `s2 Da Db`, and the original `alpha / rank` multiplier. It adds the common update once per distinct retrieved bank. The backbone is evaluated once in both variants.

This changes inference semantics while reusing the completed query-bank checkpoints. It does not retrain factors or routers, divide the entire adapter by three, or average document routes. Run it from the repository root:

```bash
python -m projects.poly_encoding.popqa_common_once \
  --official-root work/prag_popqa/official \
  --run runs/popqa_reproduction/poly2cr_query3_1ep_ieee \
  --init-adapter runs/popqa_reproduction/official/offline/qwen2.5-1.5b-instruct/rank=2_alpha=32/base_weight \
  --output-dir runs/popqa_reproduction/poly2cr_query3_common_once
```

Use a new/empty output directory. The runner verifies frozen source hashes, hashes every original checkpoint and training metadata file, replays all 300 original primary predictions, and requires exact agreement before running the new merge in both modes. It checks the original files again afterward. The per-variant `config.json` remains the unchanged training configuration; the parent `ablation.json` records the changed inference formula separately.

The [complete common-once report](results/popqa_common_once/README.md) records **15.65% parameter-only F1**, versus **3.95%** with the original Poly sum and **9.36%** for local P-RAG. With retrieved text, F1 is **19.67%**, versus **6.10%** and **20.16%**, respectively. It includes all paired question comparisons, checkpoint inventories, replay verification, and the independent scoring audit.

### Hash-grouped 10-to-2 control

The same common-once formula can be applied to the original hash-grouped checkpoints, retaining all **90 banks and 180 latent experts**. Each bank has its own separately trained common factors. For these cached retrievals, **287/300 questions retrieve three distinct banks**, and **13 retrieve two documents from one bank plus one from another**. Consequently, per-bank common-once changes the formula only for those 13 questions. It retains all three distinct common updates for the other 287.

```bash
python -m projects.poly_encoding.popqa_hash10_common_once \
  --official-root work/prag_popqa/official \
  --run runs/popqa_reproduction/poly2cr_1ep_ieee \
  --init-adapter runs/popqa_reproduction/official/offline/qwen2.5-1.5b-instruct/rank=2_alpha=32/base_weight \
  --output-dir runs/popqa_reproduction/poly2cr_hash10_common_once
```

This separate entrypoint preserves the original hash10 training-source fingerprint. It replays the complete primary evaluation, runs both control modes, hashes all 90 checkpoints before and after, and requires exact historical prediction rows for every question with three distinct banks. The completed control scores **5.39% parameter-only F1** and **12.18% text-assisted F1**, versus **5.10%** and **11.67%** with the original hash10 sum; EM is unchanged in both modes. The [hash10 common-once report](results/popqa_hash10_common_once/README.md) contains complete results and the affected-case breakdown. Comparing this variant with query-triplet banks changes both grouping and total expert capacity; it does not isolate a grouping effect.

## Topic-model interpretation tests

The [frozen-checkpoint interpretation study](results/poly_topic_study/README.md) tests two separate claims: whether text-similar documents have similar routes, and whether the learned document-to-route assignment improves encoded QA. It does not assume that a latent expert is a semantic topic or that Poly implements LDA's generative model.

The [fixed protocol](topic_probe_protocol.json) uses article-only LDA with eight topics and seed 42 as the primary semantic reference. It compares document pairs within each original bank, excludes exact duplicate passage pairs, permutes complete 84-dimensional document route vectors within banks, and bootstraps banks. TF-IDF, other fixed LDA settings, actual training-text references, low-rank update geometry, and training-order/token-exposure checks are retained as sensitivity analyses.

The QA arms preserve the trained factors and the common-once merge. Hash10 compares native routes with common-only, three fixed random derangements, and bijective swaps to semantically near or far documents. Query3 compares native, common-only and bank-mean routes. Permuting all three query3 routes is a structural null because every bank member is retrieved; both `sum(q)` and `sum(q²)` remain unchanged. Common-only removes specialization after full Poly training and is not a separately trained shared-LoRA baseline.

Code entrypoints:

- [`topic_probe_export.py`](topic_probe_export.py): read frozen checkpoints and reconstruct the original training-text exposure.
- [`topic_probe_analysis.py`](topic_probe_analysis.py): fit text references, test within-bank associations and prepare semantic donor assignments.
- [`topic_probe_run.py`](topic_probe_run.py): replay native predictions and evaluate all fixed QA interventions without optimization.
- [`topic_probe_plots.py`](topic_probe_plots.py): render training-order and complete QA comparison figures from saved artifacts.

The report retains reproduction commands, raw generations, donor maps, all sensitivity results, independent audits and source snapshots. All 300 questions in the published cache ask occupations, so these experiments have a narrower scope than broad topic discovery or inference on new documents. The primary LDA/route correlation is approximately zero; that observation should be read alongside the causal probes and the training-position association.

Focused checks:

```bash
python -m unittest discover -s projects/poly_encoding/tests -p 'test_topic_probe*.py' -v
```

## Compare saved predictions

[`popqa_compare.py`](popqa_compare.py) pairs all questions and aliases before aggregating the author's per-question scores. Point it at the baseline `predict.json`, Poly predictions, and Poly metrics:

```bash
python -m projects.poly_encoding.popqa_compare \
  --official-predictions /path/to/official/prag/total/predict.json \
  --poly-predictions runs/popqa_reproduction/poly2cr_1ep_ieee/prag_predictions.json \
  --poly-metrics runs/popqa_reproduction/poly2cr_1ep_ieee/prag_metrics.json \
  --output-dir runs/popqa_reproduction/comparison_prag
```

The report includes all paired answers, EM/F1 differences, question-pair bootstrap intervals, and adaptation storage. Published paper scores remain a separate reference column. Question bootstrap intervals describe one trained run and do not measure variation across training seeds or account for shared-bank dependence.

MTTL changes PyTorch's global matrix precision to `high` when imported. The Poly runner explicitly restores `highest` after construction and checkpoint restoration. An earlier unfinished Poly run using that import default was excluded before evaluation; the formal comparison uses the fresh `_ieee` run only.

## Verification and references

The focused tests cover private official-module imports, held-out-QA-independent grouping, PEFT factor orientation, common-branch AdamW state alignment, checkpoint restoration, exact multi-document sums, generation, and paired-report validation:

```bash
python -m unittest discover -s projects/poly_encoding/tests -v
```

- [Official P-RAG repository](https://github.com/oneal2000/PRAG/tree/43d7e143383040cbe16f800cd2139575f154184b).
- [Paper v1](https://arxiv.org/abs/2501.15915v1).
- [Small synthetic case-study guide](README.en.md).
