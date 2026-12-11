# Poly-PRAG web presentation

A 20-minute English research talk with 17 main slides and three backup slides. The presentation uses Slidev, Vue components, KaTeX equations, and editable SVG diagrams and charts. Its light academic layout takes visual direction from the [HuatuoGPT-Vision-2 oral presentation](https://latentvoyage.com/hv2-neurips26-oral/), with original Poly-PRAG content, diagrams, and project identity.

The layout uses locally bundled Crimson Pro headings and Source Sans 3 body text, a warm white canvas, purple emphasis, and persistent section navigation. Font licenses are included in `public/fonts/`.

The cover presents **Parametric Retrieval-Augmented Generation using Latent Routing of LoRA Adapters**, with the author order, affiliation numbers, and dagger marks supplied in the paper title-page image. Official institutional logos appear in their original colors and proportions. Asset provenance is recorded in `public/logos/sources.json`.

The opening follows the manuscript abstract: context RAG processes retrieved text at query time, LoRA-based PRAG moves document encoding offline, and Poly-PRAG addresses the scaling and potential redundancy of one-adapter-per-document encoding. Reduced online cost is a design motivation, not a measured speedup in this local case study.

The method section presents the final common-plus-residual formulation and bank-wise composition directly. Slide 10 adds two recorded PopQA examples: an improvement on Scooter Braun's occupation and a remaining failure on Malcolm David Kelley's occupation. Each compares the dataset reference with the actual P-RAG and Poly-PRAG outputs. The cached passage summaries describe offline encoding evidence, which was absent from the inference prompt. The examples do not establish what caused either outcome.

Slides 11–16 develop the **LDA perspective**: overlapping document knowledge, mixed topic membership, the mapping from topics to shared parameter factors, and proposed transfer and grouping experiments. Chosen topic-mixture weights are explicitly illustrative. New-document route fitting and the proposed skill interpretations are research hypotheses, with no new empirical results. The existing numerical LDA and training-order probes remain available on backup slide 20.

## Present from a shared link

The public presentation is hosted at [shuishen112.github.io/poly-prag-encoding](https://shuishen112.github.io/poly-prag-encoding/). No sign-in or software installation is needed. The [presenter view](https://shuishen112.github.io/poly-prag-encoding/#/presenter/1) includes the English script.

The main retrieval-grouped setting is labeled **Poly-PRAG**: three retrieved document occurrences share two latent experts in each bank. **Hash-grouped Poly-PRAG** groups ten document occurrences per bank with two experts.

## View the prebuilt presentation

The downloadable source bundle includes `dist/`. From the extracted project folder, run:

```sh
python3 -m http.server 3030 --directory dist
```

Open `http://localhost:3030`. This route does not require Node.js or dependency installation.

## Run locally

Requires Node.js 22.22 or later. Node.js 24 LTS is suitable.

```sh
npm ci
npm run dev
```

Open the Local URL printed by Slidev. Use the arrow keys or Space to advance through reveals and slides. Slidev provides navigation controls, an overview, and a presenter view. The cover links directly to presenter view, which includes the English script, timing, and sources.

```sh
npm run build
npm run preview
```

The production build is a static web application in `dist/`. Hash routing lets individual slides and presenter view work on static hosts. Keep the empty `public/_redirects` when deploying to Cloudflare-based hosting.

## Edit

- `slides.md`: all slide content, staged reveals, and speaker notes.
- `style.css`: typography, palette, and layouts.
- `components/EncodingMotivation.vue`: query-time context injection versus offline LoRA encoding.
- `components/AdapterBottlenecks.vue`: one-to-one adapter scaling and potential knowledge overlap.
- `components/AdapterDiagram.vue`: document allocation and shared-bank diagram.
- `components/ScoreChart.vue`: percentage bar charts, backed by the supplied values.
- `components/FactorMixDiagram.vue`: separate A/B factor mixing before multiplication.
- `components/TopicMixtures.vue`: explicitly hypothetical LDA topic mixtures.
- `components/MathBlock.vue`: LaTeX equation rendering.
- `global-top.vue`: section navigation and project identity.
- `public/experiment-data.json`: source metrics and report links.
- `public/case-study.json`: qualitative examples, accepted answers, recorded outputs, scores, retrieval IDs, and provenance.
- `public/research-perspective.json`: conceptual examples and proposed studies, separated from measured experiment data.
- `public/speaker-notes.txt`: standalone English rehearsal script.

All dependencies and fonts needed for presentation rendering are bundled in the production build, including the two open fonts and KaTeX fonts. Source-report links require internet access. A built site should be served by HTTP rather than opened using `file://`.

## Research scope

The empirical figures describe a local case study of 300 cached PopQA occupation questions using Qwen2.5-1.5B-Instruct. The final Poly-PRAG result improves the matched local P-RAG baseline. The published P-RAG reference of 18.85% F1 remains unreproduced locally. Poly-PRAG banks follow fixed cached retrieval triples, so this experiment does not establish generalization to arbitrary future queries. The routing interpretation needs broader validation across datasets and training seeds.

The slides link to immutable report snapshots from [poly-prag-encoding](https://github.com/shuishen112/poly-prag-encoding). No new training or evaluation was performed for this presentation.
