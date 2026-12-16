<script setup lang="ts">
import { computed } from 'vue'
import { useNav, useSlideContext } from '@slidev/client'

const { $page, $frontmatter } = useSlideContext()
const { slides } = useNav()
const appendixStart = computed(() =>
  slides.value.find(slide => slide.meta.slide.frontmatter.appendixStart)?.no ?? Infinity,
)
</script>

<template>
  <span v-if="$page > 2 && $page < appendixStart && $frontmatter.talkSection" class="talk-section-label">{{ $frontmatter.talkSection }}</span>
  <span v-if="$page < appendixStart" class="talk-slide-number">{{ $page }}</span>
</template>

<style scoped>
.talk-section-label,
.talk-slide-number {
  position: absolute;
  z-index: 1;
  pointer-events: none;
  color: #18384c;
  font-size: 11px;
}

.talk-section-label {
  top: 9px;
  left: 16px;
  font-weight: 600;
  opacity: 0.28;
}

.talk-slide-number {
  right: 16px;
  bottom: 9px;
  font-variant-numeric: tabular-nums;
  opacity: 0.22;
}
</style>
