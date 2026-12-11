<script setup lang="ts">
import { computed, getCurrentInstance } from 'vue'

const props = withDefaults(defineProps<{
  labels: string[]
  values: number[]
  colors?: string[]
  max?: number
  title?: string
}>(), { colors: () => [], max: 20, title: '' })

const uid = getCurrentInstance()?.uid ?? 0
const titleId = `score-chart-title-${uid}`
const descriptionId = `score-chart-description-${uid}`
const plot = { left: 65, right: 741, top: 49, bottom: 281 }
const maximum = computed(() => Number.isFinite(props.max) && props.max > 0 ? props.max : 20)
const ticks = computed(() => {
  const result: number[] = []
  for (let value = 0; value <= maximum.value; value += 5) result.push(value)
  if (result.at(-1) !== maximum.value) result.push(maximum.value)
  return result
})
const entries = computed(() => props.values.map((value, index) => ({ label: props.labels[index] ?? '', value, color: props.colors[index] ?? '#68448B' })))
const slotWidth = computed(() => (plot.right - plot.left) / Math.max(entries.value.length, 1))
const barWidth = computed(() => Math.min(110, slotWidth.value * 0.55))
const y = (value: number) => plot.bottom - Math.max(0, Math.min(value, maximum.value)) / maximum.value * (plot.bottom - plot.top)
const center = (index: number) => plot.left + slotWidth.value * (index + 0.5)
const description = computed(() => `Bar chart. ${entries.value.map(entry => `${entry.label}: ${entry.value.toFixed(2)} percent`).join('; ')}. Vertical axis: 0 to ${maximum.value} percent.`)
function lines(label: string): string[] {
  const limit = Math.max(8, Math.floor(slotWidth.value / 11.5))
  const tokens = label.split(/\s+/).flatMap(word => word.length > limit ? word.match(new RegExp(`.{1,${limit}}`, 'g')) ?? [] : [word])
  const result: string[] = []
  for (const word of tokens) {
    const last = result.length - 1
    if (last >= 0 && result[last].length + word.length + 1 <= limit) result[last] += ` ${word}`
    else result.push(word)
  }
  return result
}
</script>

<template>
  <svg class="score-chart" viewBox="0 0 760 370" role="img" :aria-labelledby="`${titleId} ${descriptionId}`" xmlns="http://www.w3.org/2000/svg">
    <title :id="titleId">{{ title || 'Parameter-only F1 comparison' }}</title>
    <desc :id="descriptionId">{{ description }}</desc>
    <text v-if="title" x="0" y="27" class="chart-title">{{ title }}</text>
    <g v-for="tick in ticks" :key="tick" class="tick">
      <line :x1="plot.left" :x2="plot.right" :y1="y(tick)" :y2="y(tick)" :class="{ baseline: tick === 0 }" />
      <text :x="plot.left - 14" :y="y(tick) + 7" text-anchor="end">{{ tick }}%</text>
    </g>
    <g v-for="(entry, index) in entries" :key="`${index}-${entry.label}`" class="series">
      <rect :x="center(index) - barWidth / 2" :y="y(entry.value)" :width="barWidth" :height="plot.bottom - y(entry.value)" :fill="entry.color" rx="4" />
      <text :x="center(index)" :y="y(entry.value) - 13" text-anchor="middle" class="value-label">{{ entry.value.toFixed(2) }}%</text>
      <text :x="center(index)" y="315" text-anchor="middle" class="category-label"><tspan v-for="(line, lineIndex) in lines(entry.label)" :key="lineIndex" :x="center(index)" :dy="lineIndex === 0 ? 0 : 25">{{ line }}</tspan></text>
    </g>
  </svg>
</template>

<style scoped>
.score-chart{display:block;width:100%;height:auto;overflow:visible;font-family:"Source Sans 3",Arial,sans-serif}
.chart-title{fill:#2E2A36;font-family:"Crimson Pro",Georgia,serif;font-size:29px;font-weight:600}
.tick line{stroke:#DDD8CF;stroke-width:1}
.tick line.baseline{stroke:#A59DAA;stroke-width:1.3}
.tick text{fill:#777381;font-size:22px;font-variant-numeric:tabular-nums}
.value-label{fill:#2E2A36;font-size:26px;font-weight:700;font-variant-numeric:tabular-nums}
.category-label{fill:#4A4652;font-size:23px}
.series rect{transition:y 450ms ease,height 450ms ease,fill 300ms ease}
@media(prefers-reduced-motion:reduce){.series rect{transition:none}}
</style>
