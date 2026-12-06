# PopQA: One-Epoch P-RAG Reproduction Attempt and Poly Comparison

**The complete 300-question evaluation did not show a Poly F1 improvement.** Common/residual Poly reduced adaptation parameters by about 80%, with lower F1 in both inference modes. The local independent-adapter baseline also fell below the paper's published P-RAG F1, so this is not a successful reproduction of the published score.

## Results

All local rows use the same cached questions/retrievals/augmentation, Qwen2.5-1.5B-Instruct, seed 42, one epoch, FP32 with highest matrix precision, rank 2, alpha 32, and official prompts and scoring. Scores are percentages.

| Inference mode | Method | EM | Token F1 |
| --- | --- | ---: | ---: |
| Parameter-only, no article text | Official P-RAG implementation | 5.00 | 9.36 |
| Parameter-only, no article text | Common/residual Poly-2 | 2.00 | 5.10 |
| Parameters + retrieved article text | Official P-RAG implementation (`combine`) | 7.00 | 20.16 |
| Parameters + retrieved article text | Common/residual Poly-2 (`combine`) | 8.67 | 11.67 |

For reference, the v1 paper reports **18.85%** P-RAG F1 and **22.61%** Combine Both F1 for Qwen2.5-1.5B on PopQA. Those published values are separate from our measured rows. [Paper v1, Table 1](https://arxiv.org/html/2501.15915v1).

In the primary parameter-only comparison, Poly loses **4.25 F1 percentage points** and **3.00 EM points**. P-RAG answers 15/300 exactly; Poly answers 6/300 exactly. Poly gains 3 exact answers and loses 12, with 3 correct in both methods. In `combine`, Poly has 5 additional exact answers but loses 8.49 F1 points overall; its observed EM gain is uncertain.

## Paired uncertainty

Differences below are Poly minus the matched local P-RAG run. We use 10,000 question-pair bootstrap replicates, seed 42.

| Mode / metric | Difference (pp) | Paired 95% interval (pp) |
| --- | ---: | ---: |
| Parameter-only EM | -3.00 | [-5.67, -0.67] |
| Parameter-only F1 | -4.25 | [-7.37, -1.21] |
| Combine EM | +1.67 | [-2.33, +5.67] |
| Combine F1 | -8.49 | [-12.45, -4.42] |

These intervals concern question sampling for a single trained run. They do not measure variation across training seeds or correct for dependence induced by shared document banks. No broad statistical claim about other corpora or model sizes follows.

## Adaptation storage

| Method | Organization | Parameters | Serialized GB |
| --- | --- | ---: | ---: |
| Independent P-RAG | 900 document-occurrence LoRAs | 1,586,995,200 | 6.368 |
| Common/residual Poly | 90 banks, 10 occurrences to 2 skills per bank | 317,565,360 | 1.283 |

Parameter/tensor-payload reduction: **79.9895%**. Serialized checkpoint reduction: **79.8592%**. GB means 1,000,000,000 bytes. Counts exclude the common frozen backbone and diagnostic logs. The baseline byte total includes safetensors weights and adapter configuration JSON; the Poly total includes its PyTorch adapter checkpoint and reconstruction metadata. Compression concerns the adapter corpus, not the entire system's storage or peak GPU memory. No inference-speed advantage is claimed; measured wall times occurred under shared GPU scheduling.

## Reproduction boundary

The primary run follows the **one epoch stated in the supplied v1 paper text**. The current [official PopQA script](https://github.com/oneal2000/PRAG/blob/43d7e143383040cbe16f800cd2139575f154184b/configs/popqa_qwen2.5-1.5b-instruct.sh) specifies **two epochs** and defaults to `combine`. Two-epoch training and the separate 600-QA warm-up setting were not run here.

Our one-epoch P-RAG F1 is **9.49 percentage points below** the v1 paper's 18.85%. The cause is unresolved. The epoch discrepancy, unavailable published initialization checkpoint, or hardware/software differences are investigation targets, not established explanations. The measured result supports a local controlled comparison; it does not establish that the published paper was reproduced or surpassed.

The runtime used Transformers 4.44.2 and PEFT 0.13.2, with PyTorch 2.14.1+cu130 on RTX PRO 6000 Blackwell instead of the original old PyTorch/A100 environment. Both methods used the same local model/tokenizer, initial PEFT adapter file, official source, and runtime packages. Package records are in [environment_freeze.txt](environment_freeze.txt).

## Training and integration checks

The [alignment audit](alignment_audit.json) passed all checks: 300 questions, 900 occurrences, 90 Poly banks, 4,500 sequences/updates per method, 913,315 nonpadding input tokens, zero truncation, matching reconstructed token IDs, matching initialization, parameter shapes, dtype and budget. Historical per-step token hashes were not logged; this audit combines source/configuration checks, independently reconstructed tokenization, and measured exposure sidecars.

The Poly router LR was fixed to 0.03 using the earlier synthetic case study. Common and residual LR were 0.0003; both methods used AdamW weight decay 0.01 and no clipping. Group membership was fixed by passage/augmentation hashes without benchmark questions or answers. No PopQA test-score search was performed.

Two integration issues were recorded transparently:

1. MTTL's import-time `high` matrix precision differed from the official process default. The incomplete first Poly run was excluded before QA evaluation, and the formal run was initialized again with explicit `highest` precision. See [precision audit](precision_audit.json) and [excluded runs](excluded_runs.json). The baseline precision audit is a fresh-process replay, rather than a historical in-process trace.
2. The author's predictor passes positional `input_ids`, while MTTL's generation decorator accepts keywords. The original evaluation attempt stopped before producing Poly predictions. The inference-only [compatibility entrypoint](../../popqa_evaluate.py) translates that argument, reuses all trained banks, and preserves prompts, tokens and scoring. Three tests verify binding, generated-token equivalence, and cleanup. [Evaluation source hashes](evaluation_compatibility.json).

The complete focused suite passed **63 tests**. [Test log](validation_tests.log). An independent audit rescored all 600 primary raw outputs with the pinned author's scorer and found **zero discrepancies**. [Independent score audit](independent_score_audit.json).

Post-training tensors are finite and routers show document variation (mean absolute q across banks approximately 0.0934). This does not establish useful routing or identify the cause of the QA loss; no learned/uniform/permuted inference ablation was performed in this PopQA run.

## Inspect or rerun

- [Primary paired report](comparison_prag/README.md), [all 300 paired primary answers](comparison_prag/case_comparison.json).
- [Combine paired report](comparison_combine/README.md), [all 300 paired combine answers](comparison_combine/case_comparison.json).
- [Machine-readable summary](summary.json), [Poly training configuration](poly2cr/config.json), [dataset/group manifest](poly2cr/dataset_manifest.json).
- [Official primary predictions](official/prag/predict.json), [Poly primary predictions](poly2cr/prag_predictions.json).
- [Frozen source snapshots](source_snapshot/), [reproduction/code guide](../../POPQA.md).

Backbone and trained adapter weights remain on the experiment server under `/workspace/poly-prag-case-20261130/runs/popqa_reproduction/`. The source package includes code, metadata, logs, metrics, and predictions, and excludes model weights. The formal Poly banks are in `poly2cr_1ep_ieee/`; `poly2cr_1ep/` is the excluded unfinished precision-mismatch run.
