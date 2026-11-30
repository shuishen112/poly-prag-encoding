# Poly Document Encoding: Best Observed Results and P-RAG Comparison

[Chinese experiment log](README.md)

The best observed **multi-skill Poly** configuration is **Poly-2 in common/residual coordinates, with router learning rate 0.03**. On our local case study it achieves **47.5% EM (19/40)** and **55.01% token F1**, using **3,528,504 adaptation parameters** and a **14.25 MB** adapter checkpoint.

On the **same local questions**, this is **+15.0 percentage points EM** and **+9.23 points F1** over ten independent document LoRAs, with approximately **80% fewer adaptation parameters**. The best local parameter-only control remains **shared LoRA / Poly-1**, at **52.5% EM and 55.89% F1**. The best multi-skill Poly result is therefore not the best overall local method.

**Comparison boundary:** the paper uses different benchmarks, retrieval, and training budgets. Our local 55.01 F1 is not evidence of outperforming the paper's P-RAG results. This is a small feasibility case study, not a benchmark reproduction.

## 1. Paper results versus our best local results

The literature rows below use **Qwen2.5-1.5B-Instruct**, matching our backbone. They are not the best scores selected across the paper's other model sizes. All QA scores in this README are percentages; paper values originally reported on a 0-1 scale have been multiplied by 100.

| Method and source | 2WQA F1 | HQA F1 | PopQA F1 | CWQ F1 | Local case EM | Local case F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper: Standard RAG, Table 1 | 24.31 | 20.73 | 9.99 | 28.23 | N/E | N/E |
| Paper: DA-RAG, Table 1 | 21.56 | 16.83 | 11.97 | 27.18 | N/E | N/E |
| Paper: FLARE, Table 1 | 10.04 | 6.98 | 6.41 | 16.47 | N/E | N/E |
| Paper: DRAGIN, Table 1 | 15.38 | 9.73 | 5.48 | 17.88 | N/E | N/E |
| Paper: P-RAG, random initialization, Table 1 | 30.25 | 21.65 | 18.85 | 32.80 | N/E | N/E |
| Paper: P-RAG + in-context RAG (Combine Both), Table 1 | 26.27 | 29.42 | 22.61 | 34.95 | N/E | N/E |
| Paper: P-RAG Warm, Table 2 | 35.42 | 27.18 | 24.18 | 50.18 | N/E | N/E |
| **Local: best observed multi-skill Poly-2** | N/E | N/E | N/E | N/E | **47.50** | **55.01** |
| Local: shared LoRA / Poly-1 control | N/E | N/E | N/E | N/E | 52.50 | 55.89 |

- **2WQA:** 2WikiMultihopQA, using the paper's **Total** column; **HQA:** HotpotQA, also using **Total**; **CWQ:** ComplexWebQuestions.
- **N/E:** no evaluation for this method/dataset combination in the corresponding study; it does not mean zero.
- Table 1 values come from PDF page 7; the warm-up row comes from Table 2 on PDF page 8 of [arXiv:2501.15915v1](https://arxiv.org/pdf/2501.15915v1). Tables 1-2 report F1; no paper EM values are inferred.
- P-RAG Warm first trains on 600 QA pairs from benchmark training sets. Combine Both supplies retrieved text as well as parameter updates. These are different protocols, not interchangeable labels for the default P-RAG method.
- The paper explains that its Total columns are not arithmetic means of the reasoning-subset scores. We transcribe the published Total values directly.

**Read this table across methods only within a fixed evaluation column. Do not subtract a paper benchmark score from a local-case score or claim a cross-dataset winner.** Poly has not been evaluated on the four paper benchmarks in this work.

## 2. Matched local case-study comparison

These rows use the same frozen checkpoint, ten fictional short articles, forty held-out questions, seed 42, and thirty training epochs. They support within-case comparisons. The independent-LoRA row is our paper-inspired local baseline, not a reproduced paper benchmark score.

| Local method | Correct / 40 | EM | Token F1 | Adapter + router parameters | Checkpoint MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ten independent document LoRAs | 13 | 32.50 | 45.78 | 17,633,280 | 71.08 |
| Shared LoRA | 21 | 52.50 | 55.89 | 1,763,328 | 7.11 |
| Poly-1 | 21 | 52.50 | 55.89 | 1,764,252 | 7.14 |
| Poly-2, independent initialization | 11 | 27.50 | 28.50 | 3,528,504 | 14.25 |
| Poly-3, independent initialization | 13 | 32.50 | 33.50 | 5,292,756 | 21.36 |
| Poly-2, shared-centered initialization | 15 | 37.50 | 37.50 | 3,528,504 | 14.25 |
| Poly-2 common/residual, router LR 0.0003 | 15 | 37.50 | 45.69 | 3,528,504 | 14.25 |
| Poly-2 common/residual, router LR 0.003 | 13 | 32.50 | 42.09 | 3,528,504 | 14.25 |
| **Poly-2 common/residual, router LR 0.03** | **19** | **47.50** | **55.01** | **3,528,504** | **14.25** |

The article-visible oracle-context reference scores 100% EM/F1; the frozen parameter-only model scores 0%/0%. Those references were evaluated without adaptation and are not thirty-epoch training results. The separate one-epoch experiment learned little: independent LoRA scored 0%/0%, Poly-2 2.5%/5.0%, and Poly-3 2.5%/2.5%. We retain those [one-epoch results](results/paper_like/summary.json), rather than presenting the thirty-epoch study as the paper's training setting.

### Storage and performance interpretation

For the best multi-skill configuration versus the matched ten-LoRA baseline:

- Adaptation parameters fall by **79.9895%**, to **20.0105%** of the baseline.
- Serialized checkpoint size falls from **71,083,207** to **14,248,759 bytes**, a **79.9548%** reduction.
- EM increases by **15.0 percentage points**; F1 increases by **9.2255 points**.
- Against shared LoRA, EM is **5.0 points lower** and F1 **0.8815 points lower**, while the Poly checkpoint is larger.

MB means 1,000,000 bytes. Checkpoint sizes include adaptation tensors and router state, exclude the common frozen backbone, and use FP32 adaptation tensors. The backbone uses BF16. Poly-1 retains redundant one-skill router parameters, explaining its slightly larger checkpoint despite functional equivalence to shared.

The paper's approximately 4.72 MB/document storage example concerns LLaMA3-8B at 16-bit precision (Section 3.4.2, PDF page 6). It is not a matched estimate for our Qwen FP32 checkpoints. The compression percentages above are calculated only from our matched local models.

## 3. What differs from the paper?

| Aspect | P-RAG paper | This case study |
| --- | --- | --- |
| Backbone used in the comparison table | Qwen2.5-1.5B-Instruct | Same model family; exact local revision recorded below |
| Corpus and evaluation | DPR Wikipedia corpus; four published QA benchmarks | Ten manually authored fictional short articles; forty evaluation questions |
| Evaluation size | First 300 questions per reasoning sub-dataset; Total is reported separately; do not infer a universal 300-question count | Exactly 30 paraphrase questions and 10 interference questions |
| Knowledge selection | BM25 retrieval, top three documents | Correct document ID supplied as an oracle; no retriever |
| Parameterization | One independent document LoRA; retrieved document updates are merged | Two shared skills in common/residual coordinates, with document-conditioned routing |
| Article text at inference | P-RAG is parameter-only; Combine Both also supplies retrieved text | No article text for parameter-only methods; context reference is labeled separately |
| Augmentation | One rewrite and three model-generated QA pairs per document | One manually authored rewrite and three fixed training QA pairs per article |
| Training budget | One epoch for document parameterization; Warm adds a separate 600-QA warm-up | Thirty epochs in the exploratory result; no trained-checkpoint warm start |
| LoRA configuration | Rank 2, alpha 32, dropout 0, FFN-only, learning rate 3e-4 | Same rank/alpha/dropout; Qwen gate/up/down FFN projections; common/residual LR 3e-4, router LR 0.03 |
| Objective and decoding | Full-sequence LM objective; chat templates and greedy decoding | Full-sequence LM objective; chat-template QA, plain-LM rewrite; greedy decoding, at most 32 new tokens |
| Reported metrics | F1 in the cited tables | Whole-output normalized EM and token F1 |

The local evaluation holds out question wording, not facts: its target facts already appear in the articles and training QA. It is a memory and paraphrase/interference test, not evidence of learning unseen facts or encoding ten full research papers. The best observed configuration was identified among experiments inspected on these same forty questions, without a separate validation set or untouched benchmark. No statistical superiority or non-inferiority claim is made.

## 4. Best observed multi-skill configuration

| Setting | Value |
| --- | --- |
| Method | `poly2cr`: common factors plus one residual pair, equivalent to two skill factor sets |
| Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Model revision | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| FFN targets | `gate_proj`, `up_proj`, `down_proj` |
| LoRA rank / alpha / dropout | 2 / 32 / 0 |
| Common / residual / router LR | 0.0003 / 0.0003 / 0.03 |
| AdamW | betas `(0.9, 0.999)`, eps `1e-8`, weight decay 0 |
| Gradient clipping | Common-factor norm clipped to 1 independently; residual + router norm clipped to 1 separately |
| Initialization | Cold shared reference; `Ac=A0`, `Bc=0`, `Da` RMS equals `A0` RMS, `Db=0`, uniform initial gates |
| Seed / batch size / epochs | 42 / 1 / 30 |
| Training exposure | 40 sequences and 3,958 tokens per epoch; 1,200 updates and 118,740 tokens total |
| Document routing | Known document IDs; 84 FFN selectors; one split |
| Hardware | NVIDIA RTX PRO 6000 Blackwell, 97,887 MiB total GPU memory |

The factors are computed as:

```text
q_d = w_d0 - w_d1
A_d = Ac + q_d * Da
B_d = Bc + q_d * Db
adapter(x, d) = (alpha / rank) * x @ A_d @ B_d
```

This stores one common pair and one residual pair, not a common LoRA plus two additional residual LoRAs. The common-factor optimizer alignment was checked with a frozen-specialization control: all thirty epoch losses, all 168 common tensors, and all forty generated answers exactly match shared. With learned routing, different gradients and trajectories are expected. [Control evidence](results/poly2cr_shared_control_30ep/comparison_vs_shared.json).

## 5. Did the router learn useful document differences?

The router-only LR comparison kept training source hashes, initialization records, data, order, budget, and non-router optimizer settings identical. Both higher learning rates were fixed before their results were evaluated. The 0.003 result is included even though it declined.

| Router LR | EM | F1 | Mean absolute q | Normalized document JS |
| --- | ---: | ---: | ---: | ---: |
| 0.0003 | 37.50 | 45.69 | 0.00775 | 0.0000854 |
| 0.003 | 32.50 | 42.09 | 0.03790 | 0.0017833 |
| **0.03** | **47.50** | **55.01** | **0.15063** | **0.0262089** |

Document JS measures the difference between document routing distributions within a layer, averaged over layers. Larger gate variation alone does not establish useful routing. We therefore performed fixed-checkpoint inference ablations:

| Trained checkpoint's router LR | Learned document routes EM / F1 | Uniform routes EM / F1 | Cyclically permuted document routes EM / F1 |
| --- | ---: | ---: | ---: |
| 0.0003 | 37.50 / 45.69 | 50.00 / 54.50 | 40.00 / 44.50 |
| 0.003 | 32.50 / 42.09 | 15.00 / 17.73 | 10.00 / 10.00 |
| **0.03** | **47.50 / 55.01** | **10.00 / 10.00** | **0.00 / 0.00** |

Uniform routing selects the checkpoint's jointly trained common factors; it is not the separately trained shared baseline. Permutation shifts the ten known document routing rows consistently across all layers while leaving questions and adaptation factors fixed. These are inference-only controls, not new training scores. All checkpoints reproduce their saved learned-route answers exactly, and all adaptation tensors are restored exactly afterward.

All four fixed post-training probes have nonzero router gradients in all three models, and none triggers specialization clipping. The learned known-document logits show no sigmoid saturation at the recorded threshold (sigmoid probability below 1e-4 or above 1 - 1e-4). These checks do not characterize every training step. The results support useful document-specific routing in the 0.03 model, while the original weak routes reduce QA performance relative to their own uniform-route ablation. They do not establish a universally optimal router LR.

## 6. Representative successes and failures

The following are raw generated answers on the same local questions.

| Question target / gold answer | Original low-LR Poly-2 | Best observed multi-skill Poly-2 | Shared |
| --- | --- | --- | --- |
| Aster Ridge signal color: `violet` | Blue | violet | Vela West |
| Lumen Vale signal color: `teal` | teal | Sapphire | teal |
| Vela West curator: `Enzo Marr` | Vela West Archive is a fictional archive in the Neral registry. Its curator is Enzo Marr. | Enzo Marr | Alden Vale |

The first row recovers a fact; the second is a regression. In the third row, the low-LR model already contains the correct fact in a longer answer, so its EM improvement partly reflects answer-format recovery. Scoring uses the complete generated output, without selecting a favorable substring. [All forty paired results](results/router_lr_comparison/case_comparison.json).

## 7. Reproduce the local result

From the repository root, in the experiment environment:

```bash
python -m projects.poly_encoding.case_study --validate-only
python -m unittest discover -s projects/poly_encoding/tests -v

python -m projects.poly_encoding.case_study \
  --model models/Qwen2.5-1.5B-Instruct --local-files-only \
  --methods poly2cr --poly-residual-scale 1.0 --epochs 30 \
  --router-lr 0.03 --device cuda --dtype bfloat16 \
  --output-dir runs/poly_encoding/poly2cr_router100x_30ep
```

`models/Qwen2.5-1.5B-Instruct` is the local model directory used on the experiment server. For an uncached setup, use `--model Qwen/Qwen2.5-1.5B-Instruct` and omit `--local-files-only`. The output directory must be empty. The supplied [fixture](data/ten_documents.json) is used by default; use `--data` for another corpus.

Twenty-nine training/backend checks passed, including common/residual gradients, independent clipping, Adam-state equivalence, and checkpoint restoration. The router-LR experiments used unchanged training source. Their analysis additionally verifies source/config equality, recomputes QA scores, and replays stored checkpoints. [Test log](results/common_residual_tests.log).

Implementation: [case_study.py](case_study.py), [common_residual.py](common_residual.py), [alignment.py](alignment.py), [analyze_router.py](analyze_router.py), and [probe_router.py](probe_router.py). This case uses its own adapter checkpoint/restore helpers; generic MTTL expert merging/export is not integrated for the common/residual container.

## 8. Evidence and references

- [Best observed multi-skill run: configuration](results/poly2cr_router100x_30ep/config.json) and [metrics](results/poly2cr_router100x_30ep/summary.json).
- [Local baseline and earlier variants](results/exploratory_30ep/summary.json); [Poly-1/shared training identity](results/audit_poly1_30ep/comparison_vs_shared.json); [shared-centered initialization](results/poly2_centered_30ep/summary.json); [default-LR common/residual run](results/poly2cr_30ep/summary.json).
- [Router-only comparison and configuration validation](results/router_lr_comparison/summary.json), [combined experiment report](results/router_lr_comparison/experiment_report.json), and [inference ablations](results/router_lr_probe/summary.json).
- [Environment package versions](results/environment_freeze.txt) and [model/hardware provenance](results/provenance.json).
- Reference paper: Weihang Su et al., *Parametric Retrieval Augmented Generation*, [arXiv:2501.15915v1](https://arxiv.org/abs/2501.15915v1). Literature numbers above were checked against the supplied v1 PDF: Table 1/page 7, Table 2/page 8, and Sections 3.2-3.4 and 4.1-4.3. [Versioned PDF](https://arxiv.org/pdf/2501.15915v1).

Training checkpoints remain on the experiment server, under the `conda` container:

```text
/workspace/poly-prag-case-20261130/runs/poly_encoding/poly2cr_router100x_30ep/poly2cr/adapter.pt
```

Only code, configurations, predictions, metrics, and diagnostics are included in the source patch. No claim is made about paper-benchmark performance, runtime superiority, or general compression of full-length papers without a matched benchmark evaluation.
