---
theme: default
title: 'Parametric Retrieval-Augmented Generation using Latent Routing of LoRA Adapters'
titleTemplate: '%s'
info: A 15-minute paper presentation introducing Poly-PRAG and its local PopQA case study
author: 'Zhan Su, Fengran Mo, Jinghan Zhang, Yuchen Hui, Jia Ao Sun, Jian-Yun Nie'
colorSchema: light
aspectRatio: 16/9
canvasWidth: 1280
routerMode: hash
fonts:
  sans: Source Sans 3
  serif: Crimson Pro
  provider: none
transition: fade-out
mdc: true
presenter: true
download: false
record: false
drawings:
  enabled: false
duration: 15min
favicon: ./favicon.svg
class: cover paper-cover
---

<div class="institution-logos" aria-label="Author institutions">
  <a href="https://www.hh.se/english.html" target="_blank" rel="noopener noreferrer"><img class="logo-halmstad" :src="'./logos/halmstad-university.svg'" alt="Halmstad University" /></a>
  <a href="https://www.rit.edu/" target="_blank" rel="noopener noreferrer"><img class="logo-rit" :src="'./logos/rit.svg'" alt="Rochester Institute of Technology" /></a>
  <a href="https://www.clemson.edu/" target="_blank" rel="noopener noreferrer"><img class="logo-clemson" :src="'./logos/clemson-university.png'" alt="Clemson University" /></a>
  <a href="https://www.umontreal.ca/" target="_blank" rel="noopener noreferrer"><img class="logo-montreal" :src="'./logos/universite-de-montreal.svg'" alt="Université de Montréal" /></a>
</div>
<div class="paper-cover-content">
<h1>Parametric Retrieval-Augmented Generation<br>using Latent Routing of LoRA Adapters</h1>
<div class="cover-model">Poly-PRAG</div>
<div class="paper-authors" aria-label="Paper authors"><span class="paper-author">Zhan Su<sup>1</sup>,</span><span class="paper-author">Fengran Mo<sup>2†</sup>,</span><span class="paper-author">Jinghan Zhang<sup>3</sup>,</span><span class="paper-author">Yuchen Hui<sup>4</sup>,</span><span class="paper-author">Jia Ao Sun<sup>4</sup>,</span><span class="paper-author">Jian-Yun Nie<sup>4†</sup></span></div>
<div class="paper-affiliations">
  <p><sup>1</sup> School of Information Technology, <strong>Halmstad University</strong>, Halmstad, Sweden</p>
  <p><sup>2</sup> Department of Computer Science, <strong>Rochester Institute of Technology</strong>, Rochester, USA</p>
  <p><sup>3</sup> School of Computing, <strong>Clemson University</strong>, Clemson, USA</p>
  <p><sup>4</sup> Department of Computer Science and Operations Research, <strong>Université de Montréal</strong>, Montreal, Canada</p>
</div>
<div class="cover-links"><a href="https://github.com/shuishen112/poly-prag-encoding" target="_blank" rel="noopener noreferrer">Code and experiments</a><a href="#/presenter/1" target="_blank" rel="noopener noreferrer">Presenter view</a></div>
</div>
<div class="cover-band"><span>Paper presentation</span><span>Poly-PRAG</span></div>

<!--
**Notes**

Timing: 0:00 to 0:30 (30 seconds).

Today I will present our work, Parametric Retrieval-Augmented Generation using Latent Routing of LoRA Adapters, or Poly-PRAG. I will begin with why we move document knowledge from the context window into LoRA parameters, then introduce shared encoding and our local PopQA comparisons.


**Sources**

- Paper title, author order, affiliation numbers, and dagger marks: title-page image supplied by the presenter.
- https://github.com/shuishen112/poly-prag-encoding
- https://www.hh.se/english.html
- https://www.rit.edu/brandportal/logos
- https://www.clemson.edu/brand/logo/level-one.html
- https://www.umontreal.ca/
-->

---
layout: default
class: research motivation-slide
---

# Why move retrieved knowledge <em>into LoRA</em>?

<div class="sub">Encode documents offline, then retrieve their LoRA representations</div>
<EncodingMotivation />
<div class="motivation-takeaway">Reuse encoded knowledge to reduce query-time context cost</div>
<div class="source"><div class="qualifier">Design aim: reduce query-time context processing. Retrieval and adapter loading remain.</div>Source: manuscript abstract supplied by the presenter, and <a href="https://arxiv.org/abs/2501.15915v1" target="_blank" rel="noopener noreferrer">Parametric RAG</a></div>

<!--
**Notes**

Timing: 0:30 to 1:50 (80 seconds).

Traditional context RAG first retrieves passages and appends them to the question. The language model then processes those passages as part of its input whenever it answers a query. Longer or repeated retrieved context adds online document processing.

The LoRA-based PRAG setting moves document encoding offline. It trains a representation ahead of time, then retrieves and activates the relevant adapter at query time. The parameter-only path uses a short question prompt rather than the retrieved article text.

The aim is to reduce query-time context processing by reusing encoded knowledge. That trades additional offline training and adapter management for potentially lower online cost. We do not measure inference speed in this local case study.


**Sources**

- Motivation and one-to-one encoding limitations: manuscript abstract image supplied by the presenter.
- https://arxiv.org/abs/2501.15915v1
-->

---
layout: default
class: research bottleneck-slide
clicks: 2
---

# One LoRA per document has <em>two bottlenecks</em>

<div class="sub">Training and storage scale with the collection, while encoded knowledge may overlap</div>
<div class="bottleneck-layout">
  <AdapterBottlenecks />
  <div class="bottleneck-text">
    <section><h2>Training and storage grow</h2><p>Every new document adds a dedicated adapter and document-specific encoding work.</p></section>
    <section v-click="1"><h2>Knowledge can be encoded repeatedly</h2><p>Related documents may store overlapping knowledge in separate adapters.</p></section>
  </div>
</div>
<div class="motivation-bridge" v-click="2">If documents share knowledge, can they also share the parameters that encode it?</div>
<div class="source">Source: manuscript abstract supplied by the presenter. Repeated motifs illustrate potential knowledge overlap.</div>

<!--
**Notes**

Timing: 1:50 to 3:20 (90 seconds).

PRAG changes where external knowledge enters the model, but the one-to-one allocation creates another scaling issue. A dedicated adapter for every document means a growing adapter collection and more document-specific encoding work as the corpus grows. Storage persists even when only a few adapters are retrieved for one query.

The second issue is potential redundancy. Related documents can contain shared knowledge, yet separate adapters may encode that information repeatedly. The repeated purple motif is a conceptual illustration, not evidence that their matrices are identical.

These are the two limitations identified in our abstract. If documents share knowledge, can they also share the parameters that encode it?


**Sources**

- Motivation and one-to-one encoding limitations: manuscript abstract image supplied by the presenter.
- https://arxiv.org/abs/2501.15915v1
-->

---
layout: default
class: research
clicks: 2
---

# Poly-PRAG shares a <em>small adapter bank</em>

<div class="sub">Each document uses a latent route over shared low-rank factors</div>
<AdapterDiagram :step="$clicks" />
<div class="two small" style="margin-top:22px"><p>Independent allocation grows with the document collection</p><p class="cyan" v-click="1">Shared factors create a smaller bank, plus learned document routes</p></div>
<div class="source"><div class="qualifier">The diagram compares parameter allocation. It makes no inference-speed claim.</div>Source: <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/common_residual.py" target="_blank" rel="noopener noreferrer">Poly-PRAG implementation</a></div>

<!--
**Notes**

Timing: 3:20 to 4:25 (65 seconds).

Poly-PRAG keeps document-specific selection while sharing the low-rank factors. Within a bank, we train a small number of latent skills. Each document learns a route over those skills, so different documents can form different combinations of the same factors.

For example, ten documents can share two skills within a bank. The collection then contains fewer factor sets, together with document routes. The approach aims to reuse shared knowledge and reduce redundancy. It can also create interference, so sharing alone does not guarantee improved question answering.

We now need to define how a document route combines the factors and how retrieved document updates compose at inference.


**Sources**

- https://arxiv.org/abs/2501.15915v1
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/common_residual.py
-->

---
layout: default
class: research
clicks: 2
---

# Poly mixes factors <em>before multiplication</em>

<div class="sub">The document route combines A and B separately</div>
<FactorMixDiagram />
<div class="method-formulas">
  <MathBlock class="purple" tex="A_d = \sum_k w_{dk} A_k" />
  <MathBlock class="blue" v-click="1" tex="B_d = \sum_k w_{dk} B_k" />
  <MathBlock v-click="2" tex="\Delta W_d = A_d B_d" />
</div>
<div class="method-router"><span><strong>Router:</strong> document occurrence ID lookup</span><span>Separate routes in 84 modules</span></div>
<p class="learning-bridge">Offline: jointly learn shared factors and document routes.</p>
<div class="source"><div class="qualifier">Displayed update equations omit the fixed LoRA scale, alpha / rank = 16.</div>Source: <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/common_residual.py" target="_blank" rel="noopener noreferrer">Poly-PRAG implementation</a></div>

<!--
**Notes**

Timing: 4:25 to 5:45 (80 seconds).

Here is the Poly operation. For a document, we first take a weighted combination of the A factors. We independently combine the B factors using the same weights. We then multiply those two combined factors to obtain the LoRA update.

This order introduces cross terms between skills. A weighted sum of complete LoRA updates would give a different matrix. The distinction becomes important when we retrieve several documents and combine their updates.

In this implementation, the router looks up a learned route using the document occurrence ID. Each adapted module has its own route, so a document has a vector of routing coordinates across the model. The router does not infer weights from the text of an unseen document. All following results concern document occurrences represented in the trained banks.

Offline encoding jointly optimizes the shared factors and the document routes on document-derived training examples. All displayed update equations omit the same fixed LoRA scale, alpha divided by rank, which equals sixteen.


**Sources**

- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/common_residual.py
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/POPQA.md
-->

---
layout: default
class: research
clicks: 1
---

# <em>Common factors</em> and residual specialization

<div class="sub">Two normalized skill weights admit common and residual coordinates</div>
<MathBlock class="compact cyan" tex="q_d = w_{d0} - w_{d1}" />
<MathBlock style="margin-top:14px" tex="\Delta W_d = (A_c + q_d D_A)(B_c + q_d D_B)" />
<div v-click="1" style="margin-top:20px">
  <MathBlock class="xl" tex="\Delta W_d = \textcolor{#68448B}{C} + \textcolor{#2F6DB5}{q_d X} + \textcolor{#D9604F}{q_d^2 Y}" />
  <div class="term-definitions">
    <MathBlock class="muted" tex="C = A_c B_c" />
    <MathBlock class="muted" tex="X = A_cD_B + D_AB_c,\quad Y = D_AD_B" />
  </div>
  <div class="term-meaning"><div><strong>Common update</strong>q = 0 uses the common update</div><div><strong>Cross terms</strong>Common and residual factors</div><div><strong>Squared residual</strong>Retains the second route moment</div></div>
</div>
<div class="source"><div class="qualifier">Each bank has two implicit skills. Equations omit the fixed LoRA scale of 16.</div>Source: <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/common_residual.py" target="_blank" rel="noopener noreferrer">Poly-PRAG implementation</a></div>

<!--
**Notes**

Timing: 5:45 to 6:55 (70 seconds).

With two normalized skill weights, define q as w zero minus w one. We write each A factor as A common plus q times D A, with the corresponding form for B. Each adapted module has its own q.

Multiplication gives three contributions. C is the common update. X contains the two products mixing common and residual factors. Y is the residual-factor product. The document update is therefore C plus q X plus q squared Y, omitting the fixed scale sixteen.

At q equal to zero, the document uses the trained common update. Changing q affects both the cross term and the squared residual.


**Sources**

- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/common_residual.py
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_common_once/README.md
-->

---
layout: default
class: research composition-slide
---

# Retrieval-time <em>composition</em>

<div class="sub">One common update per participating bank, plus document-route contributions</div>
<div class="composition-intro"><span>Poly-PRAG retrieval</span><strong>3 document occurrences, 1 bank</strong></div>
<MathBlock class="composition-update" tex="\Delta W_{\mathcal R} = \textcolor{#68448B}{C} + \textcolor{#2F6DB5}{s_1 X} + \textcolor{#D9604F}{s_2 Y}" />
<div class="composition-moments">
  <div><h2>First route moment</h2><MathBlock tex="s_1 = \sum_{d\in\mathcal R}q_d" /></div>
  <div><h2>Second route moment</h2><MathBlock tex="s_2 = \sum_{d\in\mathcal R}q_d^2" /></div>
</div>
<p class="composition-caption">With several retrieved banks, apply the rule within each bank and add their updates.</p>
<div class="source"><div class="qualifier">Each bank contributes C once. The displayed update omits the fixed LoRA scale of 16.</div>Source: <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_common_once/README.md" target="_blank" rel="noopener noreferrer">Poly-PRAG composition</a></div>

<!--
**Notes**

Timing: 6:55 to 8:05 (70 seconds).

We now compose the retrieved document routes into a bank update. In the Poly-PRAG layout, the three retrieved occurrences belong to one bank, so they share its common and residual factors.

We include the bank's common update C once. The document-specific contributions enter through two moments: s one is the sum of q, and s two is the sum of q squared. These multiply the cross term X and the squared-residual term Y. The fixed LoRA scale remains sixteen.

For retrieval spanning several banks, we apply this rule inside each participating bank, then add the bank updates. Each bank has its own factors and contributes its own common update. This defines the final inference-time composition used in the following evaluation.


**Sources**

- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_common_once/README.md
-->

---
layout: default
class: research
---

# A matched local PopQA case study

<div class="sub">300 occupation questions, with three retrieved passage occurrences per question</div>
<div class="two" style="grid-template-columns:580px 1fr;gap:56px">
  <div class="protocol"><table><tbody>
    <tr><td>Backbone</td><td>Qwen2.5-1.5B-Instruct</td></tr>
    <tr><td>Encoding</td><td>Rank 2, alpha 32, one epoch</td></tr>
    <tr><td>Precision / seed</td><td>FP32 highest / 42</td></tr>
    <tr><td>Exposure</td><td>4,500 updates per method</td></tr>
    <tr><td>Inference</td><td>Parameter-only, greedy 20 tokens</td></tr>
  </tbody></table></div>
  <div class="allocation">
    <div><span class="label">P-RAG<br><span class="detail">900 independent LoRAs</span></span><strong>900</strong></div>
    <div><span class="label">Hash-grouped Poly-PRAG<br><span class="detail">90 banks, 10 docs each, 2 experts</span></span><strong>180</strong></div>
    <div class="cyan"><span class="label">Poly-PRAG<br><span class="detail">300 banks, 3 docs each, 2 experts</span></span><strong>600</strong></div>
    <p class="small muted" style="margin-top:15px;text-align:right">Total adapters / latent experts</p>
  </div>
</div>
<div class="source"><div class="qualifier">Poly-PRAG banks use fixed cached retrieval triples. Layouts change membership and capacity.</div>Source: <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/POPQA.md" target="_blank" rel="noopener noreferrer">Local PopQA protocol</a></div>

<!--
**Notes**

Timing: 8:05 to 9:05 (60 seconds).

This local case study uses three hundred cached PopQA occupation questions with three retrieved passage occurrences each. That gives nine hundred occurrences and eight hundred ninety-one unique texts.

We use Qwen2.5-1.5B-Instruct, rank two, alpha thirty-two, one epoch, and seed forty-two. The methods share retrievals, augmentation, prompts, scoring, precision, and forty-five hundred updates.

Independent P-RAG has nine hundred adapters. Hash-grouped Poly-PRAG has ninety banks and one hundred eighty experts. Poly-PRAG has three hundred banks and six hundred experts, built from fixed retrieved triples. Bank membership and total adaptation capacity change together.


**Sources**

- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/POPQA.md
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_1ep/README.md
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_query3_1ep/README.md
-->

---
layout: default
class: research
---

# Poly-PRAG improves <em>local parameter-only QA</em>

<div class="sub">Matched local PopQA evaluation with the final Poly-PRAG bank composition</div>
<div class="split"><div><ScoreChart title="Parameter-only F1 (%)" :labels='["Local P-RAG", "Poly-PRAG"]' :values='[9.357323232323234, 15.651012223071048]' :colors='["#2F6DB5", "#68448B"]' /></div>
  <div class="result-aside">
    <div class="huge cyan">+6.29 pp</div><p class="small">versus local P-RAG</p>
    <p class="small muted">Paired 95% interval<br>+2.49 to +10.16 pp</p>
    <div class="spacer"></div>
    <div class="parameter-number">33.32% fewer</div><p class="small muted">adaptation parameters<br>1.058B versus 1.587B</p>
  </div>
</div>
<div class="source"><div class="qualifier">Published P-RAG reference: 18.85% F1 remains unreproduced locally. One seed, fixed retrieval triples.</div>Source: <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_common_once/README.md" target="_blank" rel="noopener noreferrer">Poly-PRAG results</a></div>

<!--
**Notes**

Timing: 9:05 to 10:50 (105 seconds).

The final Poly-PRAG system reaches fifteen point six five F1 in parameter-only evaluation, compared with nine point three six for the matched local P-RAG baseline. The observed difference is six point two nine percentage points. A paired question bootstrap gives a ninety-five percent interval from two point four nine to ten point one six points.

The Poly adapter collection uses about one point zero five eight billion adaptation parameters, compared with one point five eight seven billion for independent P-RAG. That is thirty-three point three two percent fewer, including routers and excluding the frozen backbone.

These results concern one training seed and three hundred cached occupation questions. The interval measures question resampling uncertainty. Poly-PRAG banks use fixed cached retrieval triples, so arbitrary future-query serving remains untested. The published P-RAG reference is eighteen point eight five F1, which our local baseline did not reproduce. The comparison therefore supports an improvement over the matched local baseline. We make no inference-speed claim.


**Sources**

- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_common_once/README.md
-->

---
layout: default
class: research case-study-slide
---

# Case study: improvements and <em>remaining errors</em>

<div class="sub">Recorded generations from the same parameter-only PopQA evaluation</div>
<div class="qualitative-cases"><section class="qualitative-case">
  <div class="case-label">An improved answer<span>test ID 6</span></div>
  <p class="case-question">What is Scooter Braun&#x27;s occupation?</p>
  <div class="case-output"><span class="case-model">Reference</span><span class="case-reference">talent manager</span></div>
  <div class="case-output"><span class="case-model">P-RAG</span><div><span class="case-answer incorrect">CEO of Roc Nation.</span><span class="case-verdict incorrect">Mismatch</span></div></div>
  <div class="case-output"><span class="case-model">Poly-PRAG</span><div><span class="case-answer correct">talent manager.</span><span class="case-verdict correct">Exact match</span></div></div>
  <p class="case-evidence"><strong>Encoding evidence:</strong> Two cached passages explicitly describe Braun as a talent manager.</p>
</section><section class="qualitative-case">
  <div class="case-label">A remaining failure<span>test ID 130</span></div>
  <p class="case-question">What is Malcolm David Kelley&#x27;s occupation?</p>
  <div class="case-output"><span class="case-model">Reference</span><span class="case-reference">actor</span></div>
  <div class="case-output"><span class="case-model">P-RAG</span><div><span class="case-answer correct">actor</span><span class="case-verdict correct">Exact match</span></div></div>
  <div class="case-output"><span class="case-model">Poly-PRAG</span><div><span class="case-answer incorrect">author.</span><span class="case-verdict incorrect">Mismatch</span></div></div>
  <p class="case-evidence"><strong>Encoding evidence:</strong> Two passages support actor. A third concerns a different David Kelley.</p>
</section></div>
<div class="source"><div class="qualifier">The cached passages were used for encoding and were absent from the inference prompt. Cases are illustrative.</div>Source: <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_common_once/case_comparison.json" target="_blank" rel="noopener noreferrer">Recorded PopQA predictions</a></div>

<!--
**Notes**

Timing: 10:50 to 12:25 (95 seconds).

These are recorded outputs from the same checkpoints and questions used in the aggregate comparison. For Scooter Braun's occupation, the dataset accepts talent manager. P-RAG generates CEO of Roc Nation, while Poly generates talent manager. The three cached passages belong to bank zero zero six, which contains two latent experts. Two of those passages explicitly support the reference occupation.

The second example shows a remaining failure. For Malcolm David Kelley, the reference is actor. P-RAG answers actor, while Poly answers author. The cached set includes a passage about another David Kelley, but this example does not establish what caused the error.

These passages were used for encoding and were not included in the inference prompt. Across all three hundred questions, twenty-five are exact matches for Poly only and nine for P-RAG only. The selected examples illustrate instance-level differences without proving that routing caused either outcome.


**Sources**

- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_common_once/case_comparison.json
- Cached encoding data SHA256: 9c2960e46bafef08bb8f60ce38f297e935c2ed7fe137fb1f24097a07a7e04dd8
-->

---
layout: default
class: research topic-analogy
---

# Testing the <em>LDA analogy</em>

<div class="sub">Shared components and document weights suggest a structural comparison</div>
<table><thead><tr><th>Component</th><th>LDA</th><th>Current Poly</th></tr></thead><tbody>
<tr><td>Shared basis</td><td>Topic-word probabilities</td><td>Low-rank parameter factors</td></tr>
<tr><td>Document representation</td><td>Topic mixture</td><td>ID- and module-specific routes</td></tr>
<tr><td>Sharing scope</td><td>Corpus-level topics</td><td>Independent basis in each bank</td></tr>
</tbody></table>
<div class="two hypothesis">
  <div><h2 class="cyan">Content organisation</h2><p>Similar documents receive similar route vectors</p></div>
  <div><h2 class="cyan">Future validation</h2><p>Test how routing contributes across datasets and seeds</p></div>
</div>
<div class="source"><div class="qualifier">The analogy is structural. Expert indices have no common semantic label across banks.</div>Source: <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/poly_topic_study/README.md" target="_blank" rel="noopener noreferrer">Topic interpretation study</a></div>

<!--
**Notes**

Timing: 12:25 to 13:15 (50 seconds).

The abstract motivates sharing more general knowledge across documents. That suggests a structural analogy with topic mixtures.

LDA mixes word distributions. Poly mixes low-rank parameter factors through document routes, with independent coordinates in each bank. This resemblance is a hypothesis about the representation, rather than evidence of semantic experts.

Here we ask whether similar document content corresponds to similar routes. The following slide reports that content-similarity probe. Broader tests of how routing contributes across datasets and training seeds are future validation.


**Sources**

- https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/poly_topic_study/README.md
-->

---
layout: default
class: research
---

# We found <em>no clear LDA alignment</em>

<div class="sub">Compare routes and document content within each Hash-grouped Poly-PRAG bank</div>
<div class="two" style="grid-template-columns:1.15fr 1fr;gap:60px">
  <div class="topic-left"><h2>LDA similarity vs route similarity</h2><div class="topic-stat">−0.0035</div><p class="small muted" style="margin-top:10px">Mean bank Spearman ρ</p><div class="interval">95% bank interval<br>[−0.0404, +0.0346]</div><p class="small muted" style="margin-top:20px">Positive-association test: p = 0.568</p></div>
  <div class="topic-right"><h2>Route RMS vs training position</h2><div class="big">−0.6339</div><p class="small muted" style="margin-top:10px">Mean bank Spearman ρ</p><p class="small muted" style="margin-top:14px">95% bank interval<br>[−0.6568, −0.6114]</p><p style="margin-top:28px">Training order deserves a controlled follow-up</p></div>
</div>
<div class="source"><div class="qualifier">Article LDA8, 90 banks. The training-position relationship is observational.</div>Source: <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/poly_topic_study/README.md" target="_blank" rel="noopener noreferrer">Topic interpretation study</a></div>

<!--
**Notes**

Timing: 13:15 to 14:15 (60 seconds).

For the semantic test, we fit an external eight-topic LDA model to the retrieved passages. Within each Hash-grouped Poly-PRAG bank, we compare LDA content similarity with similarity of the full route vectors.

The mean bank Spearman correlation is minus zero point zero zero three five. Its bank-bootstrap interval spans zero, and the positive-association permutation p value is zero point five six eight. We find no clear positive LDA alignment.

A separate diagnostic gives a much stronger negative association between route magnitude and training position. This is observational. A randomized-order experiment is needed before attributing it to a particular optimization mechanism.


**Sources**

- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/poly_topic_study/README.md
-->

---
layout: default
class: research
---

# Shared encoding and <em>future validation</em>

<div class="sub">Higher local parameter-only F1 with fewer adaptation parameters</div>
<div class="close-main">Poly-PRAG reaches 15.65% F1 with 33.32% fewer adaptation parameters.</div>
<div class="next-steps">
  <div><h2 class="cyan">Broader evaluation</h2><p>Larger datasets with<br>more diverse questions</p></div>
  <div><h2 class="cyan">Routing analysis</h2><p>More training seeds<br>and retrieval settings</p></div>
</div>
<div class="small muted" style="margin-top:35px">Questions and discussion</div>
<div class="source"><div class="qualifier">Local evidence: 300 cached occupation questions, one seed, and fixed retrieval triples.</div>Source: <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_common_once/README.md" target="_blank" rel="noopener noreferrer">Poly-PRAG results</a></div>

<!--
**Notes**

Timing: 14:15 to 15:00 (45 seconds).

The final Poly-PRAG system shares document-encoding capacity and improves the matched local parameter-only comparison while reducing the adaptation parameter collection. The qualitative examples show both corrected answers and remaining errors.

These findings come from three hundred occupation questions, one training seed, and fixed retrieval triples. The next step is to test larger and more diverse datasets, then study document routing across training seeds and retrieval settings. That broader evaluation can clarify how reliably the gains transfer and when learned routing helps.


**Sources**

- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_common_once/README.md
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/poly_topic_study/README.md
-->

---
layout: default
class: backup
---

# Final PopQA comparisons

<div class="sub">Parameter-only F1, without retrieved passage text in the prompt</div>
<table><thead><tr><th>Method</th><th class="num">Adaptation units</th><th class="num">Parameter-only F1</th></tr></thead><tbody><tr><td>Independent P-RAG</td><td class="num">900 LoRAs</td><td class="num">9.36%</td></tr>
<tr><td>Hash-grouped Poly-PRAG</td><td class="num">180 experts</td><td class="num">5.39%</td></tr>
<tr class="emphasis"><td>Poly-PRAG</td><td class="num">600 experts</td><td class="num">15.65%</td></tr></tbody></table>
<div class="source"><div class="qualifier">Published P-RAG reference: 18.85% parameter-only F1 remains unreproduced locally.</div>Source: <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_common_once/README.md" target="_blank" rel="noopener noreferrer">Poly-PRAG results</a></div>

<!--
**Notes**

Backup slide, outside the main 15-minute talk.

This table compares the final Poly-PRAG configurations with independent P-RAG. Parameter-only evaluation omits retrieved passage text from the prompt. Hash-grouped Poly-PRAG and Poly-PRAG use different bank memberships and total adaptation capacity. The published P-RAG score is a separate reference that our local baseline has not reproduced.


**Sources**

- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_1ep/README.md
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_query3_1ep/README.md
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_common_once/README.md
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_hash10_common_once/README.md
-->

---
layout: default
class: backup-dense
---

# All routing interventions

<div class="sub">F1 differences condition on fixed checkpoints and use question-pair resampling</div>
<table><thead><tr><th>Pool</th><th>Route intervention</th><th class="num">F1</th><th class="num">ΔF1 vs native, pp [95% CI]</th></tr></thead><tbody><tr><td>Hash-grouped</td><td>Native</td><td class="num">5.39%</td><td class="num">Reference</td></tr>
<tr><td>Hash-grouped</td><td>Common only</td><td class="num">5.35%</td><td class="num">-0.04 [-0.98, +0.91]</td></tr>
<tr><td>Hash-grouped</td><td>Random exchange 17</td><td class="num">5.69%</td><td class="num">+0.30 [-0.92, +1.58]</td></tr>
<tr><td>Hash-grouped</td><td>Random exchange 29</td><td class="num">6.32%</td><td class="num">+0.92 [-0.25, +2.25]</td></tr>
<tr><td>Hash-grouped</td><td>Random exchange 43</td><td class="num">5.89%</td><td class="num">+0.50 [-0.35, +1.40]</td></tr>
<tr><td>Hash-grouped</td><td>LDA-near exchange</td><td class="num">6.06%</td><td class="num">+0.67 [-0.74, +2.15]</td></tr>
<tr><td>Hash-grouped</td><td>LDA-far exchange</td><td class="num">5.69%</td><td class="num">+0.30 [-0.93, +1.50]</td></tr>
<tr><td>Retrieval-grouped</td><td>Native</td><td class="num">15.65%</td><td class="num">Reference</td></tr>
<tr><td>Retrieval-grouped</td><td>Common only</td><td class="num">15.87%</td><td class="num">+0.22 [-1.73, +2.18]</td></tr>
<tr><td>Retrieval-grouped</td><td>Bank mean</td><td class="num">15.52%</td><td class="num">-0.13 [-1.13, +0.87]</td></tr></tbody></table>
<div class="source"><div class="qualifier">Poly-PRAG retrieves all bank members. A route permutation preserves both moments exactly.</div>Source: <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/poly_topic_study/README.md" target="_blank" rel="noopener noreferrer">Topic interpretation study</a></div>

<!--
**Notes**

Backup slide, outside the main 15-minute talk.

All three random donor seeds are part of the fixed plan. Their differences are descriptive and all native-comparison F1 intervals include zero. Poly-PRAG retrieves all three members of each bank, so permutation preserves both route moments. The mean intervention changes the residual-squared variance contribution. The q=0 arm uses factors trained jointly with the full Poly system. No fresh shared-LoRA training or checkpoint pruning is part of this study.


**Sources**

- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/poly_topic_study/README.md
-->

