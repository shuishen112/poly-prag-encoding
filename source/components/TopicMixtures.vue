<script setup lang="ts">
import { getCurrentInstance } from 'vue'

const uid = getCurrentInstance()?.uid ?? 0
const titleId = `topic-mixtures-title-${uid}`
const descriptionId = `topic-mixtures-description-${uid}`
const documents = [
  { name: 'Researcher biography', people: 0.8 },
  { name: 'University history', people: 0.2 },
  { name: 'Faculty profile', people: 0.6 },
]
const bar = { left: 734, width: 326, height: 34 }
</script>

<template>
  <svg class="topic-mixtures" viewBox="0 0 1120 290" role="img" :aria-labelledby="`${titleId} ${descriptionId}`" xmlns="http://www.w3.org/2000/svg">
    <title :id="titleId">A toy illustration of mixed topic membership</title>
    <desc :id="descriptionId">Two hypothetical topics, People and Institutions, provide illustrative word cues. Three invented document profiles combine them with chosen weights: a researcher biography is eighty percent People and twenty percent Institutions, a university history is twenty percent People and eighty percent Institutions, and a faculty profile is sixty percent People and forty percent Institutions. These are illustrative mixtures, not fitted LDA output, retrieved documents, or measured Poly routes.</desc>

    <text x="0" y="29" class="heading">Two hypothetical topics</text>
    <text x="456" y="29" class="heading">Different documents, shared topics</text>
    <line x1="0" y1="44" x2="385" y2="44" class="rule" />
    <line x1="456" y1="44" x2="1120" y2="44" class="rule" />

    <rect x="0" y="70" width="7" height="61" rx="2" class="people-fill" />
    <text x="22" y="92" class="topic-name people-text">People</text>
    <text x="22" y="121" class="word-cues">researcher, career, biography</text>

    <rect x="0" y="161" width="7" height="61" rx="2" class="institutions-fill" />
    <text x="22" y="183" class="topic-name institutions-text">Institutions</text>
    <text x="22" y="212" class="word-cues">university, campus, department</text>

    <g v-for="(document, index) in documents" :key="document.name" :transform="`translate(0 ${72 + index * 65})`">
      <text x="456" y="23" class="document-name">{{ document.name }}</text>
      <rect :x="bar.left" y="0" :width="bar.width * document.people" :height="bar.height" class="people-fill" />
      <rect :x="bar.left + bar.width * document.people" y="0" :width="bar.width * (1 - document.people)" :height="bar.height" class="institutions-fill" />
      <text :x="bar.left + bar.width * document.people / 2" y="24" text-anchor="middle" class="weight">{{ Math.round(document.people * 100) }}%</text>
      <text :x="bar.left + bar.width * document.people + bar.width * (1 - document.people) / 2" y="24" text-anchor="middle" class="weight">{{ Math.round((1 - document.people) * 100) }}%</text>
    </g>

    <text x="0" y="273" class="illustration-note">Illustrative mixtures, not fitted LDA output</text>
  </svg>
</template>

<style scoped>
.topic-mixtures{display:block;width:100%;height:auto;font-family:"Source Sans 3",Arial,sans-serif}
.heading{fill:#2E2A36;font-family:"Crimson Pro",Georgia,serif;font-size:28px;font-weight:600}
.rule{stroke:#DCD7CE;stroke-width:1.2}
.topic-name{font-size:25px;font-weight:600}
.word-cues{fill:#777381;font-size:21px}
.people-fill{fill:#68448B}.institutions-fill{fill:#2F6DB5}
.people-text{fill:#68448B}.institutions-text{fill:#2F6DB5}
.document-name{fill:#2E2A36;font-size:22px}
.weight{fill:#FFFFFF;font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}
.illustration-note{fill:#777381;font-size:20px}
</style>
