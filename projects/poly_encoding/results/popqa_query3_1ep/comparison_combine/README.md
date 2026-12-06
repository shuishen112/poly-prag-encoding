# Qwen2.5-1.5B PopQA: P-RAG and Common/Residual Poly

This report compares 300 ordered PopQA question pairs from the saved runs. Inference mode: **`combine`**. `prag` supplies no article text; `combine` also supplies the cached retrieved passages.

## QA results

All scores below are percentages. The paper-reference column is separate from the locally measured columns.

| Method | Paper PopQA F1 (reference) | Local EM | Local F1 |
| --- | ---: | ---: | ---: |
| Paper P-RAG, Table 1 | 18.85 | — | — |
| Paper Combine Both, Table 1 | 22.61 | — | — |
| Local independent document LoRAs (`combine`) | — | 7.00 | 20.16 |
| Local common/residual Poly (`combine`) | — | 4.00 | 6.10 |

Paper references are from [arXiv:2501.15915v1, Table 1](https://arxiv.org/html/2501.15915v1). A difference from a published number is descriptive and does not by itself establish an exact reproduction or superiority.

## Paired local comparison

Differences are **Poly minus local P-RAG**, in percentage points. Each bootstrap replicate resamples question pairs; the same sampled indices are used for EM and F1.

| Metric | Mean difference | Paired 95% bootstrap interval |
| --- | ---: | ---: |
| EM | -3.00 | [-6.33, +0.33] |
| F1 | -14.06 | [-17.74, -10.33] |

Poly has a lower observed F1; the paired 95% bootstrap interval is entirely negative.

Exact-match disagreements: **9 gained**, **18 lost**, 3 correct in both, and 270 incorrect in both. Two-sided exact McNemar p = 0.122078.

Bootstrap: 10,000 samples, seed 42. These intervals describe question sampling for one trained run; they do not measure variation across training seeds or correct for dependence from shared documents/banks.

## Adaptation storage

| Local method | Adaptation parameters | Serialized checkpoint MB |
| --- | ---: | ---: |
| Independent document LoRAs | 1,586,995,200 | 6367.96 |
| Common/residual Poly | 1,058,198,400 | 4273.53 |

Poly uses **33.32% fewer adaptation parameters**. The independent baseline count is calculated as 1,763,328 parameters per rank-2 Qwen adapter × 900 retrieved passage occurrences. This does not deduplicate repeated passages. MB means 1,000,000 bytes, excludes the frozen backbone, and includes saved Poly router state. Baseline checkpoint bytes are omitted unless explicitly supplied.

## Protocol and interpretation

Recorded Poly protocol: epochs **1**, dtype **float32**, rank **2**, alpha **32**, group size **3**, **300** banks, common/residual LR **0.0003**, and router LR **0.03**.

The primary one-epoch experiment follows the v1 paper's stated budget. The current upstream PopQA shell script specifies two epochs and defaults to `combine`; those are separate protocols. Model weights, cached retrieval/augmentation, prompts, answer extraction, optimizer settings, token exposure, and decoding must match for the local method comparison. Ordered question/alias alignment and Poly aggregate scores are validated by this report; prediction files alone do not prove all training settings match.

The server run uses the existing PyTorch 2.14 / Blackwell environment rather than the paper's A100 environment. The router learning rate 0.03 was selected in the earlier synthetic case study, before this PopQA evaluation; no PopQA score was used to tune it. Grouping uses passage and augmentation hashes, without held-out benchmark questions or answers. Shared factor training across a fixed retrieved-document corpus is part of the proposed method and differs from independent document training.

Per-question EM/F1 are the scores stored by the author's evaluator; this report aggregates them without introducing another text scorer. Raw generations and extracted answers are preserved for every pair in [case_comparison.json](case_comparison.json). Complete numerical results, input hashes, and protocol metadata are in [comparison.json](comparison.json).

## Sources

- [P-RAG v1 paper](https://arxiv.org/html/2501.15915v1).
- [Official repository](https://github.com/oneal2000/PRAG), [PopQA configuration](https://github.com/oneal2000/PRAG/blob/main/configs/popqa_qwen2.5-1.5b-instruct.sh), [training](https://github.com/oneal2000/PRAG/blob/main/src/encode.py), [inference](https://github.com/oneal2000/PRAG/blob/main/src/inference.py), and [scoring](https://github.com/oneal2000/PRAG/blob/main/src/utils.py).
