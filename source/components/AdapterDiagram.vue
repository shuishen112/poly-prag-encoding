<script setup lang="ts">
import { computed, getCurrentInstance } from 'vue'

const props = withDefaults(defineProps<{ step?: number }>(), { step: 2 })
const uid = getCurrentInstance()?.uid ?? 0
const titleId = `adapter-title-${uid}`
const descId = `adapter-description-${uid}`
const independentArrowId = `adapter-independent-arrow-${uid}`
const sharedArrowId = `adapter-shared-arrow-${uid}`
const routeColor = computed(() => props.step >= 2 ? '#68448B' : '#A9A2AD')
const documents = [1, 2, 3]
</script>

<template>
  <svg class="adapter-diagram" viewBox="0 0 1120 350" role="img" :aria-labelledby="`${titleId} ${descId}`" xmlns="http://www.w3.org/2000/svg">
    <title :id="titleId">Independent document adapters and shared Poly factors</title>
    <desc :id="descId">Three documents use three independent LoRAs on the left. On the right, learned document-ID weights combine two latent skills in one local bank. Every bank has its own factors.</desc>
    <defs>
      <marker :id="independentArrowId" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 1 L 9 5 L 0 9 Z" fill="#A9A2AD" /></marker>
      <marker :id="sharedArrowId" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 1 L 9 5 L 0 9 Z" :fill="routeColor" /></marker>
    </defs>

    <g class="independent">
      <text x="0" y="28" class="panel-label">Independent document adapters</text>
      <g v-for="(document, index) in documents" :key="document" :transform="`translate(0 ${75 + index * 82})`">
        <rect x="1" y="0" width="181" height="56" rx="9" class="document-node" />
        <g transform="translate(17 12)" class="document-icon"><path d="M2 1H18L25 8V31H2Z"/><path d="M18 1V9H25M7 15H20M7 21H20M7 26H16"/></g>
        <text x="111" y="36" text-anchor="middle" class="node-label">Document {{ document }}</text>
        <path d="M 182 28 H 276" class="independent-route" :marker-end="`url(#${independentArrowId})`" />
        <rect x="278" y="0" width="156" height="56" rx="9" class="adapter-node" />
        <g transform="translate(294 16)" class="adapter-icon"><rect x="0" y="0" width="24" height="17" rx="2"/><rect x="5" y="7" width="24" height="17" rx="2"/></g>
        <text x="373" y="36" text-anchor="middle" class="node-label">LoRA {{ document }}</text>
      </g>
      <text x="217" y="337" text-anchor="middle" class="caption">One adapter per document</text>
    </g>

    <g class="shared" :class="{ revealed: step >= 1 }" :aria-hidden="step < 1">
      <text x="528" y="28" class="panel-label">A shared bank of skills</text>
      <g class="route-paths" :style="{ stroke: routeColor }">
        <path d="M 662 99 H 688 V 178 H 717" :marker-end="`url(#${sharedArrowId})`" />
        <path d="M 662 181 H 717" :marker-end="`url(#${sharedArrowId})`" />
        <path d="M 662 263 H 688 V 184 H 717" :marker-end="`url(#${sharedArrowId})`" />
        <path d="M 883 181 H 951" :marker-end="`url(#${sharedArrowId})`" />
      </g>
      <g v-for="(document, index) in documents" :key="document" :transform="`translate(528 ${73 + index * 82})`">
        <rect width="134" height="54" rx="9" class="document-node" />
        <g transform="translate(12 12)" class="document-icon"><path d="M2 1H16L22 7V29H2Z"/><path d="M16 1V8H22M7 14H17M7 20H17"/></g>
        <text x="86" y="23" text-anchor="middle" class="small-node-label"><tspan x="86">Document</tspan><tspan x="86" dy="23">ID {{ document }}</tspan></text>
      </g>
      <rect x="718" y="139" width="165" height="84" rx="10" class="router-node" :class="{ active: step >= 2 }" />
      <text x="800.5" y="173" text-anchor="middle" class="node-label"><tspan x="800.5">Learned</tspan><tspan x="800.5" dy="27">ID weights</tspan></text>
      <rect x="952" y="79" width="166" height="224" rx="12" class="bank-node" />
      <text x="1035" y="111" text-anchor="middle" class="bank-label">Local bank</text>
      <rect x="968" y="133" width="134" height="56" rx="8" class="skill-node skill-zero" />
      <rect x="982" y="150" width="18" height="22" rx="2" class="factor-zero" />
      <text x="1047" y="169" text-anchor="middle" class="node-label">Skill 0</text>
      <rect x="968" y="218" width="134" height="56" rx="8" class="skill-node skill-one" />
      <rect x="982" y="235" width="18" height="22" rx="2" class="factor-one" />
      <text x="1047" y="254" text-anchor="middle" class="node-label">Skill 1</text>
      <text x="824" y="337" text-anchor="middle" class="caption accent">Two latent skills in each bank</text>
    </g>
  </svg>
</template>

<style scoped>
.adapter-diagram{display:block;width:100%;height:auto;overflow:visible;font-family:"Source Sans 3",Arial,sans-serif}
.panel-label{fill:#2E2A36;font-family:"Crimson Pro",Georgia,serif;font-size:29px;font-weight:600}
.node-label{fill:#2E2A36;font-size:22px;font-weight:600}
.small-node-label{fill:#2E2A36;font-size:20px;font-weight:500}
.bank-label{fill:#68448B;font-size:22px;font-weight:700}
.caption{fill:#777381;font-size:22px}
.accent{fill:#68448B}
.document-node{fill:#FFFFFF;stroke:#D4CEC4;stroke-width:1.7}
.document-icon{fill:none;stroke:#928997;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round}
.adapter-node{fill:#F1EBF6;stroke:#BFAECC;stroke-width:1.7}
.adapter-icon rect{fill:#FFFFFF;stroke:#916BA4;stroke-width:1.5}
.router-node{fill:#FFFFFF;stroke:#BFAECC;stroke-width:1.7;transition:stroke 350ms ease,fill 350ms ease}
.router-node.active{fill:#F1EBF6;stroke:#68448B;stroke-width:2}
.bank-node{fill:#FFFFFF;stroke:#BFAECC;stroke-width:1.7}
.skill-node{stroke-width:1.3}
.skill-zero{fill:#F1EBF6;stroke:#BFAECC}
.skill-one{fill:#E6EEF8;stroke:#A6BFDB}
.factor-zero{fill:#916BA4}
.factor-one{fill:#6B96C9}
.independent-route{fill:none;stroke:#A9A2AD;stroke-width:2}
.route-paths{fill:none;stroke-width:2.25;stroke-linejoin:round;transition:stroke 350ms ease}
.shared{opacity:0;transition:opacity 400ms ease}
.shared.revealed{opacity:1}
@media(prefers-reduced-motion:reduce){.shared,.route-paths,.router-node{transition:none}}
</style>
