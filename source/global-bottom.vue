<script setup>
import { useNav } from '@slidev/client'
const { currentPage }=useNav()
</script>
<template>
  <div v-if="currentPage>1&&currentPage<=15" class="deck-footer">
    <span>Poly-PRAG</span>
    <span>{{ String(currentPage).padStart(2,'0') }} / 15</span>
  </div>
</template>
