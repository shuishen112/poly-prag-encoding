<script setup>
import { computed } from 'vue'
import { useNav } from '@slidev/client'
const { currentPage }=useNav()
const sections=[{name:'Motivation',start:2,end:4},{name:'Method',start:5,end:7},{name:'Results',start:8,end:10},{name:'LDA perspective',start:11,end:16},{name:'Outlook',start:17,end:17},{name:'Backup',start:18,end:20}]
const visible=computed(()=>currentPage.value>1 && currentPage.value<=20)
</script>
<template>
  <div v-if="visible" class="academic-chrome">
    <nav class="section-nav" aria-label="Presentation sections">
      <a v-for="section in sections" :key="section.name" :href="`#/${section.start}`" :class="{active:currentPage>=section.start&&currentPage<=section.end}" :aria-current="currentPage>=section.start&&currentPage<=section.end?'step':undefined">{{ section.name }}</a>
    </nav>
    <div class="project-mark" aria-label="Poly-PRAG">
      <svg viewBox="0 0 28 28" aria-hidden="true"><rect x="1" y="1" width="10" height="10" rx="2"/><rect x="17" y="1" width="10" height="10" rx="2"/><rect x="1" y="17" width="10" height="10" rx="2"/><rect x="17" y="17" width="10" height="10" rx="2"/></svg>
      <span>Poly-PRAG</span>
    </div>
    <div class="header-hairline"></div>
  </div>
</template>
