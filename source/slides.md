---
theme: default
title: 'Parametric Retrieval-Augmented Generation using Latent Routing of LoRA Adapters'
titleTemplate: '%s'
info: A 20-minute paper presentation introducing Poly-PRAG and its local PopQA case study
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
duration: 20min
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
class: research perspective
---

# Why expect <em>shared knowledge components?</em>

<div class="sub">Documents overlap in recurring patterns while retaining their own facts</div>
<div class="knowledge-overlap">
  <div class="document-examples">
    <div><h2>Researcher biography</h2><p>A person's <span class="purple">role</span> and <span class="blue">institution</span></p></div>
    <div><h2>University history</h2><p>An <span class="blue">institution</span>, its people and milestones</p></div>
    <div><h2>Faculty profile</h2><p>A person's <span class="purple">role</span>, <span class="blue">affiliation</span> and work</p></div>
  </div>
  <div class="sharing-question"><h2>A possible source of reuse</h2><p>Related documents may share the capacity that represents recurring knowledge patterns.</p><div class="perspective-takeaway">Encode a document through a combination of reusable components.</div></div>
</div>
<div class="source"><div class="qualifier">Conceptual examples. Reusable semantic skills remain a research hypothesis.</div>Source: <a href="https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf" target="_blank" rel="noopener noreferrer">LDA, Blei et al. (2003)</a></div>

<!--
**Notes**

Timing: 12:25 to 13:25 (60 seconds).

The motivation extends beyond storing fewer adapters. Documents are different, but their knowledge often has recurring structure. A researcher biography and a faculty profile can both describe a person's role and institutional affiliation. A university history overlaps with them through people and institutions, while contributing its own events and facts.

With one independent adapter per document, each document gets a separate parameter allocation. Poly gives us a way to ask whether part of that capacity could be shared and recombined. A document could then have its own profile over reusable components.

The examples here are conceptual. We have not identified a people expert or an institution expert in our checkpoints. They motivate a representation we would like to investigate. LDA provides a familiar model in which this kind of mixed membership is explicit.


**Sources**

- https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/common_residual.py
-->

---
layout: default
class: research perspective lda-mixtures-slide
---

# LDA: one document, <em>several latent topics</em>

<div class="sub">A document has its own mixture over a shared collection of word distributions</div>
<TopicMixtures />
<div class="lda-equation"><MathBlock tex="p(v\mid d) = \sum_{k=1}^{K} \theta_{dk}\,\phi_{kv}" /><span>document weights × topic word probabilities</span></div>
<div class="source">Source: <a href="https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf" target="_blank" rel="noopener noreferrer">LDA, Section 3</a></div>

<!--
**Notes**

Timing: 13:25 to 14:30 (65 seconds).

In LDA, each topic is a probability distribution over words. Each document has its own mixture over those topics. When describing a word in a document, the model combines the shared topic distributions using the document's topic proportions.

The purple and blue bars illustrate this mixed membership. We chose all of these proportions for the explanation. They are not fitted LDA results. A researcher biography is mostly associated with the people topic in this illustration, while a university history emphasizes institutions. A faculty profile uses both.

The point is that a document does not need a single exclusive category. It can combine shared components in its own proportions. The equation expresses that idea in word-probability space. This is the intuition we want to carry into document encoding with adapters.


**Sources**

- https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf
-->

---
layout: default
class: research perspective
---

# From word mixtures to <em>parameter mixtures</em>

<div class="sub">The shared idea is mixed membership, while the objects and learning objectives differ</div>
<table class="analogy-table"><thead><tr><th>Question</th><th>LDA</th><th>Poly-PRAG</th></tr></thead><tbody>
<tr><td>What is shared?</td><td>Topic word distributions</td><td>LoRA factor pairs</td></tr>
<tr><td>What describes a document?</td><td>Topic proportions</td><td>Skill weights in each module</td></tr>
<tr><td>What trains the components?</td><td>Observed word patterns</td><td>Document-derived LM loss</td></tr>
<tr><td>What does the mixture produce?</td><td>Word probabilities</td><td>A parameter update</td></tr>
</tbody></table>
<p class="analogy-caveat">Poly mixes A and B separately, introducing cross terms between skills.</p>
<div class="source"><div class="qualifier">Structural analogy. Current Poly routes are specific to each bank and module.</div>Source: <a href="https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf" target="_blank" rel="noopener noreferrer">LDA</a>, <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/common_residual.py" target="_blank" rel="noopener noreferrer">Poly-PRAG implementation</a></div>

<!--
**Notes**

Timing: 14:30 to 15:40 (70 seconds).

The correspondence is useful if we are precise about what is being mixed. LDA shares word distributions across documents. Poly shares low-rank factor pairs. LDA gives a document topic proportions. Our Poly implementation gives each document occurrence learned skill weights in each adapted module.

The learning signal also changes. LDA models observed word patterns. Poly jointly learns factors and routes using language-model training examples derived from the documents. Its components are optimized to change generation, so they need not resemble word-frequency topics.

There is an important mathematical boundary to the analogy. Poly mixes A factors and B factors separately, then multiplies them. That creates cross terms. We are not taking a convex mixture of complete LoRA updates, and we are not implementing LDA's generative model or Dirichlet prior. The common principle is a shared basis with document-specific mixed membership.


**Sources**

- https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/common_residual.py
-->

---
layout: default
class: research perspective route-transfer-slide
---

# Could a shared bank <em>encode a new document?</em>

<div class="sub">A proposed transfer experiment: freeze the factors and fit only a new document route</div>
<div class="route-transfer">
  <div><span class="transfer-stage">A trained bank</span><h2>Shared factor pairs</h2><p>Keep the bank's factors fixed</p><div class="factor-pair"><span>A₀, B₀</span><span>A₁, B₁</span></div></div>
  <div><span class="transfer-stage">A new document</span><h2>New route weights</h2><p>Fit weights from document-derived encoding examples</p><div class="route-symbol">w<sub>new</sub></div></div>
  <div><span class="transfer-stage">Held-out questions</span><h2>Factual QA</h2><p>Test held-out questions about facts in the encoded document</p><div class="transfer-readout">Does the shared bank transfer?</div></div>
</div>
<p class="transfer-caption">Potential benefit: reuse the bank while learning a small new document representation.</p>
<div class="source"><div class="qualifier">Proposed study. Current inference uses trained document-ID routes.</div>Source: <a href="https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf" target="_blank" rel="noopener noreferrer">LDA, Blei et al. (2003)</a></div>

<!--
**Notes**

Timing: 15:40 to 16:55 (75 seconds).

This analogy suggests a concrete transfer experiment. In a topic model, shared topics provide a basis for describing another document. For Poly, we could first train a bank on a collection of documents and then freeze its factor pairs.

For a new document, we would select a bank and learn only its new route weights using document-derived encoding examples. We would then test held-out questions about facts in the encoded document. The document can contain the evaluated facts, while evaluation question-answer pairs remain excluded from route fitting. The question is whether the existing basis contains enough reusable capacity to represent the new document's knowledge.

If this works, encoding an additional document might require fitting a much smaller representation. It is a possibility, not a measured benefit. Arbitrary new facts may require changing the factors. Our current router is a learned document-ID lookup, so this proposed adaptation is different from automatically routing unseen text. Bank selection and text-conditioned routing would need their own design and evaluation.


**Sources**

- https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/common_residual.py
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/poly_topic_study/README.md
-->

---
layout: default
class: research perspective
---

# Reusable skills may capture <em>more than topics</em>

<div class="sub">A parameter basis can be studied at the level of content, relations or model behavior</div>
<div class="candidate-patterns">
<div><h2>Semantic content</h2><p>People, institutions<br>or scientific concepts</p><span>Do related subjects share components?</span></div>
<div><h2>Relation patterns</h2><p>Person–occupation<br>or person–affiliation</p><span>Does the same relation transfer across subjects?</span></div>
<div><h2>Model behavior</h2><p>Entity recall<br>or connecting facts</p><span>Does a component change a recurring behavior?</span></div>
</div>
<div class="basis-insight">A reusable skill need not have a single human-readable topic label.</div>
<div class="source"><div class="qualifier">Candidate interpretations for future study. Learned semantic expert labels are not established.</div>Source: <a href="https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf" target="_blank" rel="noopener noreferrer">LDA, Blei et al. (2003)</a></div>

<!--
**Notes**

Timing: 16:55 to 18:05 (70 seconds).

LDA offers a useful starting point, but it should not determine every interpretation of a learned parameter basis. We can consider several possibilities. A component might organize semantic content, such as people or institutions. It might instead help represent a relation that occurs across subjects, such as a person having an occupation or an affiliation.

A third possibility concerns model behavior. A parameter direction might support a recurring computation, such as recalling an entity or connecting facts, without corresponding to a recognizable word topic. These are candidate explanations to investigate, not descriptions we have established for our experts.

This distinction helps us formulate better tests. Word-topic similarity examines one interpretation. Transfer on factual questions and controlled interventions examine others. We should also compare components within a bank, because expert indices have no common semantic identity across independently trained banks.


**Sources**

- https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/common_residual.py
- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/poly_topic_study/README.md
-->

---
layout: default
class: research perspective
---

# Turn the analogy into <em>testable predictions</em>

<div class="sub">Test reusable capacity and the conditions that make sharing effective</div>
<div class="perspective-experiments">
  <div><h2>Transfer to unseen documents</h2><p>Freeze a trained bank and fit new routes.</p><p>Evaluate held-out factual QA against matched adaptation baselines.</p><strong>Prediction: useful factors can support new document profiles.</strong></div>
  <div><h2>Control document grouping</h2><p>Compare semantic and random banks.</p><p>Match expert count, rank and training exposure across multiple seeds.</p><strong>Prediction: the right sharing structure can improve encoding.</strong></div>
</div>
<p class="experiment-diagnostic">Also test whether route relationships survive randomized training order.</p>
<div class="source"><div class="qualifier">Proposed studies. <a href="#/20">Existing exploratory diagnostics are in backup.</a></div>Source: <a href="https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf" target="_blank" rel="noopener noreferrer">LDA</a>, <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/poly_topic_study/README.md" target="_blank" rel="noopener noreferrer">Local interpretation study</a></div>

<!--
**Notes**

Timing: 18:05 to 19:15 (70 seconds).

The value of the analogy is that it leads to predictions we can test. First, freeze a learned bank and adapt routes for unseen documents. Compare held-out factual QA against appropriate baselines, with adaptation exposure and parameter budgets reported. Successful transfer would provide evidence that the factors contain reusable capacity.

Second, study the structure of sharing. Form banks using document semantics and compare them with random grouping while keeping the number of experts, rank and training exposure fixed. Repeat across seeds so a favorable partition or document order does not dominate the interpretation.

We can also randomize training order and examine whether relationships between content and routes remain stable within banks. Our existing exploratory diagnostics are retained in backup. They do not establish topic-specialized experts. The broader motivation remains interesting because it gives us specific experiments connecting compact representations, document transfer and factual knowledge retention.


**Sources**

- https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf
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
  <div><h2 class="cyan">Routing analysis</h2><p>Held-out document transfer<br>and controlled bank construction</p></div>
</div>
<div class="small muted" style="margin-top:35px">Questions and discussion</div>
<div class="source"><div class="qualifier">Local evidence: 300 cached occupation questions, one seed, and fixed retrieval triples.</div>Source: <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/popqa_common_once/README.md" target="_blank" rel="noopener noreferrer">Poly-PRAG results</a></div>

<!--
**Notes**

Timing: 19:15 to 20:00 (45 seconds).

The final Poly-PRAG system shares document-encoding capacity and improves the matched local parameter-only comparison while reducing the adaptation parameter collection. The qualitative examples show both corrected answers and remaining errors.

These findings come from three hundred occupation questions, one training seed, and fixed retrieval triples. The next step is to test larger and more diverse datasets, then study document routing across training seeds and retrieval settings. That broader evaluation can clarify how reliably the gains transfer and when learned routing helps.

The LDA perspective adds a research direction: can a reusable factor bank represent new documents through small document-specific mixtures? Our next experiments should test that transfer directly, while checking factual retention.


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

Backup slide, outside the main 20-minute talk.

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

Backup slide, outside the main 20-minute talk.

All three random donor seeds are part of the fixed plan. Their differences are descriptive and all native-comparison F1 intervals include zero. Poly-PRAG retrieves all three members of each bank, so permutation preserves both route moments. The mean intervention changes the residual-squared variance contribution. The q=0 arm uses factors trained jointly with the full Poly system. No fresh shared-LoRA training or checkpoint pruning is part of this study.


**Sources**

- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/poly_topic_study/README.md
-->

---
layout: default
class: research
---

# Exploratory LDA and training-order probes

<div class="sub">Compare routes and document content within each Hash-grouped Poly-PRAG bank</div>
<div class="two" style="grid-template-columns:1.15fr 1fr;gap:60px">
  <div class="topic-left"><h2>LDA similarity vs route similarity</h2><div class="topic-stat">−0.0035</div><p class="small muted" style="margin-top:10px">Mean bank Spearman ρ</p><div class="interval">95% bank interval<br>[−0.0404, +0.0346]</div><p class="small muted" style="margin-top:20px">Positive-association test: p = 0.568</p></div>
  <div class="topic-right"><h2>Route RMS vs training position</h2><div class="big">−0.6339</div><p class="small muted" style="margin-top:10px">Mean bank Spearman ρ</p><p class="small muted" style="margin-top:14px">95% bank interval<br>[−0.6568, −0.6114]</p><p style="margin-top:28px">Training order deserves a controlled follow-up</p></div>
</div>
<div class="source"><div class="qualifier">Eight-topic LDA, 90 hash-grouped banks. The training-position relationship is observational.</div>Source: <a href="https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/poly_topic_study/README.md" target="_blank" rel="noopener noreferrer">Topic interpretation study</a></div>

<!--
**Notes**

Backup slide, outside the main 20-minute talk.

For the semantic test, we fit an external eight-topic LDA model to the retrieved passages. Within each Hash-grouped Poly-PRAG bank, we compare LDA content similarity with similarity of the full route vectors.

The mean bank Spearman correlation is minus zero point zero zero three five. Its bank-bootstrap interval spans zero, and the positive-association permutation p value is zero point five six eight. We find no clear positive LDA alignment.

A separate diagnostic gives a much stronger negative association between route magnitude and training position. This is observational. A randomized-order experiment is needed before attributing it to a particular optimization mechanism.


**Sources**

- https://github.com/shuishen112/poly-prag-encoding/blob/862db6a6728e57993ab20b7f351c4e7de7ebc531/projects/poly_encoding/results/poly_topic_study/README.md
-->

