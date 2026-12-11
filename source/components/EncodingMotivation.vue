<script setup lang="ts">
import { getCurrentInstance } from 'vue'
const uid=getCurrentInstance()?.uid ?? 0
const titleId='encoding-motivation-title-'+uid
const descId='encoding-motivation-desc-'+uid
const arrowId='encoding-motivation-arrow-'+uid
const offlineArrowId='encoding-offline-arrow-'+uid
</script>

<template>
  <svg class="encoding-motivation" viewBox="0 0 1120 310" role="img" :aria-labelledby="titleId+' '+descId" xmlns="http://www.w3.org/2000/svg">
    <title :id="titleId">Context RAG reads retrieved passages while PRAG retrieves encoded adapters</title>
    <desc :id="descId">Both query paths use retrieval. In context RAG, the query and retrieved passages enter the language model's prompt. In the parameter-only PRAG path shown here, documents are encoded offline into LoRA adapters, and the query retrieves the appropriate adapter for the model. The diagram illustrates where document processing occurs and reports no measured latency or speedup.</desc>
    <defs>
      <marker :id="arrowId" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L9 5L0 9Z" fill="#A69CA9"/></marker>
      <marker :id="offlineArrowId" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L9 5L0 9Z" fill="#68448B"/></marker>
    </defs>

    <text x="4" y="43" class="lane-title context-title">Context RAG</text>
    <rect x="210" y="7" width="290" height="64" rx="9" class="context-input"/>
    <text x="355" y="33" text-anchor="middle" class="node-label"><tspan x="355">Query + retrieved</tspan><tspan x="355" dy="25">passages</tspan></text>
    <path d="M500 39H596" class="query-path" :marker-end="'url(#'+arrowId+')'"/>
    <rect x="598" y="7" width="180" height="64" rx="9" class="model-node"/>
    <text x="688" y="47" text-anchor="middle" class="node-label">LLM</text>
    <path d="M778 39H840" class="query-path" :marker-end="'url(#'+arrowId+')'"/>
    <rect x="842" y="7" width="170" height="64" rx="9" class="answer-node"/>
    <text x="927" y="47" text-anchor="middle" class="node-label">Answer</text>
    <text x="210" y="98" class="context-caption">Read retrieved text in the query-time prompt</text>

    <text x="4" y="149" class="offline-label"><tspan x="4">Offline</tspan><tspan x="4" dy="25">encoding</tspan></text>
    <rect x="210" y="130" width="150" height="42" rx="7" class="offline-node"/>
    <text x="285" y="158" text-anchor="middle" class="offline-node-label">Documents</text>
    <path d="M360 151H418" class="offline-path" :marker-end="'url(#'+offlineArrowId+')'"/>
    <rect x="420" y="130" width="210" height="42" rx="7" class="encoder-node"/>
    <text x="525" y="158" text-anchor="middle" class="offline-node-label">LoRA encoding</text>
    <path d="M630 151H698" class="offline-path" :marker-end="'url(#'+offlineArrowId+')'"/>
    <rect x="700" y="130" width="180" height="42" rx="7" class="offline-node"/>
    <text x="790" y="158" text-anchor="middle" class="offline-node-label">Adapter store</text>
    <path d="M790 172V190H688V207" class="store-path" :marker-end="'url(#'+offlineArrowId+')'"/>
    <text x="812" y="197" class="retrieval-label">Retrieve and load</text>

    <text x="4" y="249" class="lane-title prag-title">PRAG</text>
    <rect x="210" y="209" width="290" height="64" rx="9" class="prag-input"/>
    <text x="355" y="235" text-anchor="middle" class="node-label"><tspan x="355">Query</tspan><tspan x="355" dy="25">Short prompt</tspan></text>
    <path d="M500 241H596" class="query-path" :marker-end="'url(#'+arrowId+')'"/>
    <rect x="598" y="209" width="180" height="64" rx="9" class="adapted-node"/>
    <text x="688" y="249" text-anchor="middle" class="node-label">LLM + adapter</text>
    <path d="M778 241H840" class="query-path" :marker-end="'url(#'+arrowId+')'"/>
    <rect x="842" y="209" width="170" height="64" rx="9" class="answer-node"/>
    <text x="927" y="249" text-anchor="middle" class="node-label">Answer</text>
    <text x="210" y="302" class="prag-caption">Inject encoded knowledge as LoRA parameters</text>
  </svg>
</template>

<style scoped>
.encoding-motivation{display:block;width:100%;height:auto;overflow:visible;font-family:"Source Sans 3",Arial,sans-serif}
.lane-title{font-family:"Crimson Pro",Georgia,serif;font-size:29px;font-weight:600}
.context-title{fill:#2F6DB5}.prag-title{fill:#68448B}
.node-label{fill:#2E2A36;font-size:23px;font-weight:600}
.context-input{fill:#E6EEF8;stroke:#A6BFDB;stroke-width:1.6}
.prag-input,.adapted-node{fill:#F1EBF6;stroke:#BFAECC;stroke-width:1.6}
.model-node,.answer-node{fill:#FFF;stroke:#DCD7CE;stroke-width:1.6}
.query-path{fill:none;stroke:#A69CA9;stroke-width:2}
.context-caption{font-size:21px;fill:#2F6DB5}
.prag-caption{font-size:21px;fill:#68448B}
.offline-label{font-size:22px;font-weight:600;fill:#777381}
.offline-node{fill:#FFF;stroke:#CFC7D3;stroke-width:1.4}
.encoder-node{fill:#F1EBF6;stroke:#BFAECC;stroke-width:1.4}
.offline-node-label{font-size:21px;fill:#68448B;font-weight:600}
.offline-path{fill:none;stroke:#68448B;stroke-width:1.8}
.store-path{fill:none;stroke:#916BA4;stroke-width:1.6;stroke-dasharray:5 4;stroke-linejoin:round}
.retrieval-label{font-size:20px;fill:#68448B;font-weight:600}
</style>
