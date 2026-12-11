<script setup lang="ts">
import { getCurrentInstance } from 'vue'
const uid=getCurrentInstance()?.uid ?? 0
const titleId='adapter-bottleneck-title-'+uid
const descId='adapter-bottleneck-desc-'+uid
const arrowId='adapter-bottleneck-arrow-'+uid
const documents=[1,2,3]
const cells=[0,1,2,3,4,5]
</script>

<template>
  <svg class="adapter-bottlenecks" viewBox="0 0 590 300" role="img" :aria-labelledby="titleId+' '+descId" xmlns="http://www.w3.org/2000/svg">
    <title :id="titleId">One adapter per document creates a growing collection with potential knowledge overlap</title>
    <desc :id="descId">Three documents each receive their own dedicated LoRA adapter. Repeated purple motifs indicate potential overlap in the knowledge encoded by separate adapters. These motifs are a conceptual illustration, not measured values or a claim that adapter weights or matrices are identical.</desc>
    <defs><marker :id="arrowId" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L9 5L0 9Z" fill="#A69CA9"/></marker></defs>

    <g v-for="(document,index) in documents" :key="document" :transform="'translate(0 '+(16+index*75)+')'">
      <rect x="8" y="0" width="178" height="54" rx="8" class="document-node"/>
      <path d="M25 13H42L49 20V42H25Z M42 13V20H49" class="document-icon"/>
      <path d="M30 26H43M30 31H43M30 36H39" class="document-lines"/>
      <text x="63" y="35" class="node-label">Document {{ document }}</text>
      <path d="M186 27H276" class="adapter-path" :marker-end="'url(#'+arrowId+')'"/>
      <rect x="278" y="0" width="294" height="54" rx="8" class="adapter-node"/>
      <text x="299" y="35" class="node-label">LoRA {{ document }}</text>
      <g transform="translate(425 13)" class="overlap-motif">
        <rect v-for="cell in cells" :key="cell" :x="(cell%3)*16" :y="Math.floor(cell/3)*16" width="12" height="12" rx="2"/>
      </g>
      <rect x="486" y="13" width="12" height="28" rx="2" class="document-specific"/>
      <rect :x="510+index*13" y="13" width="10" height="28" rx="2" class="document-specific secondary"/>
    </g>
    <rect x="278" y="245" width="16" height="16" rx="3" class="overlap-key"/>
    <text x="305" y="260" class="overlap-label">Potential knowledge overlap</text>
    <text x="8" y="293" class="caption">One adapter per document</text>
  </svg>
</template>

<style scoped>
.adapter-bottlenecks{display:block;width:100%;height:auto;overflow:visible;font-family:"Source Sans 3",Arial,sans-serif}
.document-node{fill:#FFF;stroke:#DCD7CE;stroke-width:1.5}
.adapter-node{fill:#FFF;stroke:#CFC7D3;stroke-width:1.5}
.node-label{font-size:22px;font-weight:600;fill:#2E2A36}
.document-icon{fill:#F8F6F1;stroke:#777381;stroke-width:1.5;stroke-linejoin:round}
.document-lines{fill:none;stroke:#A69CA9;stroke-width:1.3}
.adapter-path{fill:none;stroke:#A69CA9;stroke-width:1.8}
.overlap-motif,.overlap-key{fill:#916BA4}
.document-specific{fill:#6B96C9}.document-specific.secondary{fill:#B5C9DF}
.overlap-label{fill:#68448B;font-size:20px;font-weight:600}
.caption{font-family:"Crimson Pro",Georgia,serif;fill:#2E2A36;font-size:25px;font-weight:600}
</style>
