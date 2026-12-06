# Are Poly Experts Organised Like Topics?

The primary LDA8 content/route correlation is -0.0035 (95% bank interval -0.0404 to +0.0346; positive-association permutation p = 0.568). Hash10 native F1 is 5.39%; the three route-exchange F1 scores range from 5.69% to 6.32%.

hash10: native F1 5.39% versus common-only 5.35%; query3: native F1 15.65% versus common-only 15.87%. These are posthoc interventions on the same full Poly-trained factors; paired uncertainty is reported below.

The prespecified content/route test did not detect a positive LDA-like association. The functional probes below separately test whether the correct document-to-route assignment affects question answering. Those are distinct claims: useful document-specific routing need not form interpretable topic axes.

This study adds no training. It reuses the completed common-factor-plus-residual Poly checkpoints, with one common update per participating bank in every inference arm. All 300 cached PopQA questions are evaluated for each of ten prespecified arms, yielding 3,000 new raw generations. Both native arms exactly replay their earlier common-once outputs.

## Scope of the analogy

[LDA](https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf) models a document using a mixture over topics defined by word probabilities. Here, each document ID has a learned pair of expert weights in each of 84 adapted modules. Those weights select trainable low-rank factors; they are not vocabulary distributions. Expert indices also have no shared meaning across independently trained banks or modules.

With `q = w0 - w1`, the unscaled document update can be written as:

```text
U(q) = Ac Bc + q X + q^2 Y
X = Ac Db + Da Bc
Y = Da Db
```

Because the A and B factors are mixed separately, the effective update is quadratic in q, rather than a direct linear mixture of complete LoRA updates. The experiments test observable content organisation and functional routing in this parameterisation. They cannot establish that Poly is a generative topic model or that its experts correspond one-to-one with LDA topics.

## Data and fixed checkpoints

| Run | Documents per bank | Banks | Latent experts per bank | Total latent experts | Adaptation parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hash10, primary | 10 | 90 | 2 | 180 | 317,565,360 |
| Query3, secondary | 3 | 300 | 2 | 600 | 1,058,198,400 |

The runs use the same 900 retrieved document occurrences from 300 questions, containing 891 unique passage texts. Every evaluation question asks for an occupation. Retrieved excerpts are 100 words each and include biography fragments, ambiguous names and unrelated distractors. Query answer aliases are not document-topic labels and were never supplied to the topic models. The two bank layouts differ in membership and capacity, so cross-layout performance is descriptive rather than a controlled estimate of grouping alone.

The earlier [ten-document synthetic fixture](../../data/ten_documents.json) has three explicitly named institution types (4 observatories, 3 seed libraries, 3 archives) within a repeated registry template. Those small lexical classes would be an illustration, not evidence of general topic discovery. [Dataset audit](dataset_audit.json).

## Content/route association

The primary text reference is batch LDA with 8 topics, seed 42 and 50 iterations, fitted to original retrieved passages only. Count-vectorisation uses English stop words, minimum document frequency 3, maximum frequency 0.9, at most 5,000 features, and alphabetic tokens of at least three characters. Text similarity is the cosine of the square roots of the topic-mixture vectors, also known as the Bhattacharyya coefficient.

For each bank, the statistic is Spearman correlation between text similarity and negative mean squared distance across the complete 84-coordinate route vectors. The primary statistic averages bank correlations equally. Exact duplicate-text pairs are excluded: 4,042 of 4,050 hash10 pairs remain. A bank with constant values or fewer than three eligible pairs contributes zero and remains in the analysis.

The null permutes complete route vectors within each bank 1,999 times, retaining each fixed text-based mask and reranking the selected distances. These statistical null permutations can contain fixed points. The 95% interval resamples the 90 banks 10,000 times. Topic fits and checkpoints stay fixed; this interval does not capture topic-fit or training-seed variation.

| Reference / geometry | Mean bank Spearman | 95% bank bootstrap interval | Positive-association permutation p |
| --- | ---: | --- | ---: |
| **Primary: article LDA8, seed42 / routes** | -0.0035 | [-0.0404, +0.0346] | 0.5680 |
| Article LDA8 / weight-update geometry | -0.0098 | [-0.0460, +0.0285] | 0.6905 |
| Article TF-IDF / routes | +0.0053 | [-0.0308, +0.0423] | 0.3720 |
| Article LDA4 / routes | +0.0020 | [-0.0338, +0.0385] | 0.4510 |
| Article LDA12 / routes | +0.0116 | [-0.0265, +0.0505] | 0.3120 |
| Article LDA8, seed43 / routes | +0.0007 | [-0.0385, +0.0409] | 0.4915 |
| Actual training-text LDA8 / routes | +0.0220 | [-0.0106, +0.0556] | 0.1240 |
| Actual training-text TF-IDF / routes | -0.0077 | [-0.0415, +0.0257] | 0.6560 |
| Article LDA8 / routes, all pairs | +0.0005 | [-0.0374, +0.0392] | 0.5085 |
| Article LDA8 / routes, also remove TF-IDF > 0.8 | -0.0039 | [-0.0409, +0.0342] | 0.5740 |

Only the first row is the primary positive-association test. All other rows are prespecified sensitivities; their p-values are descriptive and not multiplicity-adjusted. Actual training text reconstructs the five official encoding sequences per document after truncation, including generated rewrites and QA. That sensitivity can reveal effects of augmented content that differ from the original article.

Weight-update distance is computed from the exported low-rank Gram products, retaining the original scale of 16. It measures the squared Frobenius distance between the parameter updates, averaged across modules. It is a parameter diagnostic rather than an exact measure of behavioral similarity.

![Bank correlation distributions](semantic/primary_bank_correlations.png)

![Prespecified semantic sensitivities](semantic/semantic_sensitivity.png)

## Training-order and exposure checks

| Hash10 diagnostic | Mean bank Spearman | 95% bank bootstrap interval |
| --- | ---: | --- |
| Route RMS vs within-bank training position | -0.6339 | [-0.6568, -0.6114] |
| Mean absolute route vs training position | -0.5954 | [-0.6237, -0.5685] |
| Route RMS vs document training tokens | +0.0565 | [-0.0115, +0.1229] |
| Mean absolute route vs training tokens | +0.0716 | [+0.0039, +0.1367] |

The strong negative association with training position is substantially larger than the observed LDA association. It shows that route magnitude is organised by a nonsemantic training variable in these checkpoints. Sequential optimisation or optimizer-state dynamics are possible explanations; this study does not randomise training order or identify that mechanism. The observation does not prove that every aspect of the learned routes is nonsemantic.

![Training position and route magnitude](figures/training_order_routes.png)

## Functional route interventions

All arms share the exact trained factor tensors, cached retrievals, model, common-once merge, official parameter-only prompt and scorer, FP32/highest precision, and greedy generation limited to 20 tokens. No optimizer steps are added. Training originally used rank 2, alpha 32, dropout 0, one epoch, batch size 1, common/residual learning rate 0.0003, router learning rate 0.03, AdamW weight decay 0.01 and no clipping.

- **Native** retains each document's learned routes.
- **Common only** sets every q to zero, retaining each participating bank's trained common update and removing its mixed and residual-squared terms. It is not a separately trained shared-adapter baseline.
- **Route exchange** assigns a donor's entire 84-coordinate route vector to each document, using a full within-bank bijection with no fixed points. All original route vectors and their cross-module dependence are preserved. Seeds 17, 29 and 43 are all reported.
- **LDA-near / LDA-far exchange** use full derangements that minimise / maximise total within-bank Hellinger distance under the fixed article LDA8 model. These assignments use text only and are fixed before QA outcomes.
- **Bank mean**, used for query3, gives all bank members their module-wise average q.

### Hash10: seven prespecified arms

| Arm | EM (%) | F1 (%) | F1 difference from native, pp [95% interval] | Changed raw predictions |
| --- | ---: | ---: | --- | ---: |
| Native routes | 2.00 | 5.39 | Reference | 0 |
| Common factors only (q = 0) | 2.33 | 5.35 | -0.04 [-0.98, +0.91] | 188 |
| Route derangement, seed 17 | 2.00 | 5.69 | +0.30 [-0.92, +1.58] | 214 |
| Route derangement, seed 29 | 2.00 | 6.32 | +0.92 [-0.25, +2.25] | 208 |
| Route derangement, seed 43 | 2.33 | 5.89 | +0.50 [-0.35, +1.40] | 213 |
| LDA-near route exchange | 2.33 | 6.06 | +0.67 [-0.74, +2.15] | 209 |
| LDA-far route exchange | 2.00 | 5.69 | +0.30 [-0.93, +1.50] | 217 |

The three route-exchange F1 scores average **5.97%**, with a sample SD of **0.32 percentage points** across donor permutations. They are not independent training runs. The native reference is **5.39%**.

### Query3: secondary mechanism checks

| Arm | EM (%) | F1 (%) | F1 difference from native, pp [95% interval] | Changed raw predictions |
| --- | ---: | ---: | --- | ---: |
| Native routes | 10.33 | 15.65 | Reference | 0 |
| Common factors only (q = 0) | 9.67 | 15.87 | +0.22 [-1.73, +2.18] | 154 |
| Mean route within each bank | 10.33 | 15.52 | -0.13 [-1.13, +0.87] | 6 |

QA intervals resample the 300 question pairs 10,000 times, seed 42. They condition on the frozen checkpoints and each donor plan; they do not measure training-seed variation or correct dependence between questions sharing banks. These multiple intervention intervals are descriptive.

An interval covering zero does not establish equivalence or noninferiority. The low native hash10 F1 also limits sensitivity to further degradation. Common-only acts on factors already trained jointly with the residual/router; it does not reproduce the optimisation trajectory of a separately trained shared LoRA. Every arm retains the full original checkpoint files and parameter inventory.

![Every prespecified QA arm](figures/qa_ablation.png)

For query3, each question retrieves all three members of its own bank. Any permutation of document routes leaves both sum(q) and sum(q²) unchanged and therefore leaves the merged update unchanged. A route-ID shuffle is consequently a structural null in this layout, so no extra GPU shuffle arm is presented. The bank-mean intervention preserves sum(q) and removes within-bank route variance from sum(q²). It changes only the residual-squared contribution relative to native; common-only removes both non-common contributions. A query3 difference therefore tests residual computation, not whether route IDs are correctly assigned among those three fully retrieved documents.

## Near/far distance diagnostics

The following distances are realised changes from the native document routes. LDA-near/far exchange changes semantic distance and can also change route and weight-update displacement. Any performance gap between these arms is therefore not a clean causal effect of topic similarity alone.

| Hash10 exchange | Mean LDA Hellinger distance | Mean route RMS displacement | Mean update Frobenius displacement | Exact-text duplicate donors |
| --- | ---: | ---: | ---: | ---: |
| Route derangement, seed 17 | 0.7877 | 0.151681 | 0.632157 | 1 |
| Route derangement, seed 29 | 0.7765 | 0.151821 | 0.633387 | 2 |
| Route derangement, seed 43 | 0.7909 | 0.151529 | 0.631629 | 1 |
| LDA-near route exchange | 0.4145 | 0.151493 | 0.629056 | 14 |
| LDA-far route exchange | 0.9171 | 0.151744 | 0.632381 | 0 |

LDA-far minus LDA-near F1 is **-0.37 percentage points**, with a descriptive question-pair interval of **[-1.61, +0.75]**. This comparison includes the displacement differences above.

![Near/far intervention distances](semantic/intervention_distances.png)

## What the text teacher learned

These top words describe the external article LDA8 reference; they do not label Poly experts. Some topic components reflect common domains, while others can reflect entity names or biographical vocabulary. This narrow corpus cannot establish broad domain-topic generalisation.

| LDA topic | Highest-weight words |
| ---: | --- |
| 0 | film, director, award, born, national, directed, best, won, dundas, festival |
| 1 | born, album, released, howard, film, john, song, new, known, band |
| 2 | born, member, university, politician, party, served, minister, elected, state, school |
| 3 | born, known, series, school, wilson, joyce, british, television, american, june |
| 4 | occupational, born, social, vermont, august, american, olin, dash, served, john |
| 5 | born, known, american, music, song, occupational, smith, university, new, school |
| 6 | born, american, new, television, played, known, journalist, role, music, magazine |
| 7 | born, new, american, charles, york, known, later, band, september, states |

## Verification and numerical boundary

- Both native 300-question prediction files exactly match the historical common-once references before non-native arms run. [Hash10 replay](hash10/native_replay.json), [query3 replay](query3/native_replay.json).
- SHA256 inventories before and after evaluation are identical for all 390 checkpoint files plus six training metadata files. [Hash10 verification](hash10/verification.json), [query3 verification](query3/verification.json).
- The [semantic independent audit](semantic_independent_audit.json) reconstructs count-matrix entries from text and vocabulary, TF-IDF similarities, theta/Gram pair values, all observed and bank-bootstrap statistics, and the primary LDA8 route/update and article TF-IDF route null distributions. Every near/far donor plan also matches an independent exact assignment optimum.
- The [full independent audit](independent_audit.json) rescores all 3,000 new raw generations plus 600 historical reference generations using the pinned author scorer, checks every arm, donor bijection, prescribed shuffle seed, native replay, paired comparison, source hash and frozen-file inventory. No scoring discrepancies were found.
- Semantic analysis uses exported CPU routes. Inference retains native CUDA-captured routes. Their logged maximum absolute coordinate differences are bounded by 5e-7. [Hash10 rounding record](hash10/route_export_rounding.json), [query3 rounding record](query3/route_export_rounding.json). Nonzero CUDA q digests are not reconstructed exactly from the rounded CPU export; the audit records this boundary, and exact native replay provides the inference compatibility check.
- The native guard initially compared in-memory retrieval tuples with JSON lists, rejecting otherwise identical saved files before any non-native arms. Recorded execution amendments correct the serialization check and reuse those same 600 native generations. Training, prompts, decoding and learned weights are unchanged. Original and continuation source snapshots are retained with each run.
- **24 focused tests passed**, covering whole-vector intervention maps, unchanged factors/snapshots, route moments, update geometry, semantic statistics and native replay serialization. [Validation log](validation_tests.log).
- The [preregistered protocol](exports/preregistered_protocol.json), [semantic plan](semantic/analysis_plan.json), [hash10 arm plans](hash10/arm_plans.json), and [query3 arm plans](query3/arm_plans.json) make the tested choices reviewable. Every prespecified arm and sensitivity is retained.

## Reproduce and inspect

Use the prepared environment and cached model/checkpoints from [POPQA.md](../../POPQA.md). These example commands run from the repository root into a fresh `runs/poly_topic_study_fresh` directory. Adjust the official repository and local model paths to their installed locations.

```bash
python -m projects.poly_encoding.topic_probe_export --hash-run runs/popqa_reproduction/poly2cr_1ep_ieee --query-run runs/popqa_reproduction/poly2cr_query3_1ep_ieee --official-root work/prag_popqa/official --model models/Qwen2.5-1.5B-Instruct --output-dir runs/poly_topic_study_fresh/exports

python -m projects.poly_encoding.topic_probe_analysis --routes runs/poly_topic_study_fresh/exports/routes.json --documents runs/poly_topic_study_fresh/exports/documents.json --output-dir runs/poly_topic_study_fresh/semantic --permutations 1999 --bootstraps 10000 --seed 42

python -m projects.poly_encoding.topic_probe_run --study hash10 --run runs/popqa_reproduction/poly2cr_1ep_ieee --official-root work/prag_popqa/official --reference-predictions runs/popqa_reproduction/poly2cr_hash10_common_once/common_once/prag_predictions.json --routes-export runs/poly_topic_study_fresh/exports/routes.json --intervention-maps runs/poly_topic_study_fresh/semantic/intervention_maps.json --output-dir runs/poly_topic_study_fresh/hash10

python -m projects.poly_encoding.topic_probe_run --study query3 --run runs/popqa_reproduction/poly2cr_query3_1ep_ieee --official-root work/prag_popqa/official --reference-predictions runs/popqa_reproduction/poly2cr_query3_common_once/common_once/prag_predictions.json --routes-export runs/poly_topic_study_fresh/exports/routes.json --output-dir runs/poly_topic_study_fresh/query3

python -m projects.poly_encoding.topic_probe_plots --root runs/poly_topic_study_fresh
```

Use new output directories. The export references both completed checkpoint runs; inference verifies their frozen configuration and source hashes. Topic assignments must be produced before evaluating the semantic exchange arms. The inference command requires the appropriate historical common-once prediction file for its strict native guard.

`--resume-native` was used only for the documented archived recovery after the serialization guard issue. A fresh run with the corrected runner uses the commands above without that flag. Recovery accepts a completed native arm only after validating its bytes, original source, protocol, weights, input hashes, donor plans and actual captured-route digest; it does not silently resume arbitrary partial intervention arms.

The recorded package versions are:

| Package | Version |
| --- | --- |
| matplotlib | 3.11.2 |
| numpy | 2.4.6 |
| peft | 0.13.2 |
| scikit-learn | 1.9.1 |
| scipy | 1.17.1 |
| torch | 2.14.1+cu130 |
| transformers | 4.44.2 |

The study concerns one trained checkpoint set on a fixed cached retrieval workload. It does not test newly arriving documents, a text-conditioned router, retraining under topic supervision, or generalisation across unrelated task domains. The local one-epoch P-RAG result still does not reproduce the paper reference; these routing probes do not change that status.

The null primary result concerns the chosen text teacher and route geometry. It does not rule out semantic information in other projections or after different training. Randomising within-bank training order across matched runs would directly test the strongest observed nuisance; that follow-up is outside this frozen-checkpoint study.

- [Machine-readable summary](summary.json) and [all 300 paired cases in both bank layouts](case_comparison.json).
- [Complete semantic outputs](semantic/), including all prespecified sensitivities and resampling arrays.
- [Hash10 raw arms](hash10/arms/) and [query3 raw arms](query3/arms/).
- [Exported documents](exports/documents.json), [routes and update Gram geometry](exports/routes.json), and [source snapshots](source_snapshot/).
- [Hash10 common-once baseline](../popqa_hash10_common_once/README.md) and [query3 common-once baseline](../popqa_common_once/README.md).
