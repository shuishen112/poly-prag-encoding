<script setup lang="ts">
import { getCurrentInstance } from 'vue'

const uid = getCurrentInstance()?.uid ?? 0
const titleId = `factor-mix-title-${uid}`
const descId = `factor-mix-description-${uid}`
const arrowId = `factor-mix-arrow-${uid}`
const arrowPurpleId = `factor-mix-purple-arrow-${uid}`
const cells = [0, 1, 2, 3, 4, 5]
</script>

<template>
  <svg class="factor-mix-diagram" viewBox="0 0 1120 210" role="img" :aria-labelledby="`${titleId} ${descId}`" xmlns="http://www.w3.org/2000/svg">
    <title :id="titleId">Poly mixes factors before multiplying them</title>
    <desc :id="descId">Skill zero supplies factors A zero and B zero. Skill one supplies factors A one and B one. A document's same learned weights independently mix the A factors into A d and the B factors into B d. Only then are A d and B d multiplied to produce delta W d. The colored matrix cells illustrate structure and do not represent measured values.</desc>
    <defs>
      <marker :id="arrowId" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 1 L 9 5 L 0 9 Z" fill="#AAA1AD" /></marker>
      <marker :id="arrowPurpleId" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 1 L 9 5 L 0 9 Z" fill="#68448B" /></marker>
    </defs>

    <g class="source-pairs">
      <text x="12" y="32" class="stage-label">Shared skills</text>
      <rect x="12" y="51" width="207" height="60" rx="9" class="skill skill-zero" />
      <rect x="12" y="129" width="207" height="60" rx="9" class="skill skill-one" />
      <text x="29" y="89" class="pair-label">Skill 0</text>
      <text x="29" y="167" class="pair-label">Skill 1</text>
      <text x="127" y="89" class="factor-label">A₀</text><text x="173" y="89" class="factor-label">B₀</text>
      <text x="127" y="167" class="factor-label">A₁</text><text x="173" y="167" class="factor-label">B₁</text>
    </g>

    <g class="paths">
      <path d="M219 81H250V79H323" :marker-end="`url(#${arrowId})`" />
      <path d="M219 159H250V79H323" :marker-end="`url(#${arrowId})`" />
      <path d="M219 81H275V159H323" :marker-end="`url(#${arrowId})`" />
      <path d="M219 159H323" :marker-end="`url(#${arrowId})`" />
    </g>

    <g>
      <text x="326" y="32" class="stage-label">Separate weighted mixtures</text>
      <rect x="325" y="51" width="195" height="60" rx="9" class="mix-node" />
      <rect x="325" y="129" width="195" height="60" rx="9" class="mix-node" />
      <text x="422.5" y="89" text-anchor="middle" class="mix-label">Mix A factors</text>
      <text x="422.5" y="167" text-anchor="middle" class="mix-label">Mix B factors</text>
      <text x="622" y="112" text-anchor="middle" class="weight-label"><tspan x="622">Same document</tspan><tspan x="622" dy="23">weights</tspan></text>
      <path d="M545 119H535V90H522M535 119V150H522" class="weights-line" />
    </g>

    <g class="output-paths">
      <path d="M520 81H725" :marker-end="`url(#${arrowId})`" />
      <path d="M520 159H725" :marker-end="`url(#${arrowId})`" />
    </g>

    <g>
      <rect x="727" y="53" width="109" height="56" rx="9" class="factor-node" />
      <rect x="727" y="131" width="109" height="56" rx="9" class="factor-node" />
      <g transform="translate(743 68)" class="matrix purple"><rect v-for="cell in cells" :key="cell" :x="(cell % 2) * 10" :y="Math.floor(cell / 2) * 9" width="7" height="6" rx="1" /></g>
      <g transform="translate(743 146)" class="matrix blue"><rect v-for="cell in cells" :key="cell" :x="(cell % 3) * 9" :y="Math.floor(cell / 3) * 11" width="6" height="8" rx="1" /></g>
      <text x="799" y="89" text-anchor="middle" class="factor-label">A<tspan class="subscript" dy="5">d</tspan></text>
      <text x="799" y="167" text-anchor="middle" class="factor-label">B<tspan class="subscript" dy="5">d</tspan></text>
    </g>

    <g class="product-paths">
      <path d="M836 81H861V120H886" :marker-end="`url(#${arrowId})`" />
      <path d="M836 159H861V120H886" :marker-end="`url(#${arrowId})`" />
    </g>
    <circle cx="912" cy="120" r="24" class="multiply-node" />
    <text x="912" y="129" text-anchor="middle" class="multiply-label">×</text>
    <path d="M936 120H971" class="final-path" :marker-end="`url(#${arrowPurpleId})`" />
    <rect x="973" y="83" width="135" height="74" rx="10" class="update-node" />
    <text x="1040.5" y="131" text-anchor="middle" class="update-label">ΔW<tspan class="subscript" dy="5">d</tspan></text>
    <text x="917" y="32" text-anchor="middle" class="stage-label">Multiply</text>
  </svg>
</template>

<style scoped>
.factor-mix-diagram{display:block;width:100%;height:auto;overflow:visible;font-family:"Source Sans 3",Arial,sans-serif}
.stage-label{font-family:"Crimson Pro",Georgia,serif;font-size:25px;font-weight:600;fill:#2E2A36}
.weight-label{font-size:21px;font-weight:600;fill:#68448B}
.pair-label,.mix-label{font-size:22px;font-weight:600;fill:#4A4652}
.factor-label{font-family:"Crimson Pro",Georgia,serif;font-size:29px;font-weight:600;fill:#2E2A36}
.subscript{font-family:"Source Sans 3",Arial,sans-serif;font-size:20px;font-weight:500}
.skill{stroke-width:1.5}
.skill-zero{fill:#F1EBF6;stroke:#BFAECC}
.skill-one{fill:#E6EEF8;stroke:#A6BFDB}
.mix-node,.factor-node{fill:#FFFFFF;stroke:#CFC7D3;stroke-width:1.6}
.paths{fill:none;stroke:#AAA1AD;stroke-width:1.7;stroke-linejoin:round}
.output-paths,.product-paths{fill:none;stroke:#AAA1AD;stroke-width:1.7;stroke-linejoin:round}
.weights-line{fill:none;stroke:#916BA4;stroke-width:1.5;stroke-dasharray:4 4}
.matrix.purple{fill:#916BA4}.matrix.blue{fill:#6B96C9}
.multiply-node{fill:#F1EBF6;stroke:#BFAECC;stroke-width:1.5}
.multiply-label{font-size:32px;fill:#68448B;font-weight:500}
.final-path{fill:none;stroke:#68448B;stroke-width:2.1}
.update-node{fill:#F1EBF6;stroke:#916BA4;stroke-width:1.8}
.update-label{font-family:"Crimson Pro",Georgia,serif;font-size:36px;font-weight:600;fill:#68448B}
</style>
