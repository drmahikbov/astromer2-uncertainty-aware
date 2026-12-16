<script setup>
import { computed, ref, watch } from 'vue'

const props = defineProps({
  model: { type: String, required: true },
  clicks: { type: Number, required: true },
})
const radius = props.model === 'radius'
const plots = import.meta.glob('./part4-plots/{radius,hybrid}-*.svg', {
  eager: true, query: '?url', import: 'default',
})
const views = { noise: 'By noise', best: 'Best 10', worst: 'Worst 10' }
const descriptions = {
  noise: 'Stars 511, 1338 and 579 in order of increasing measurement uncertainty.',
  best: 'The ten stars with the lowest STRUCTURED forward KL, in ascending order.',
  worst: 'The ten stars with the highest STRUCTURED forward KL, in descending order.',
}
const view = ref('noise')
const wide = ref(false)
watch(() => props.clicks, n => {
  view.value = 'noise'
  wide.value = radius && n > 0
}, { immediate: true })
const figure = computed(() => {
  const stem = wide.value ? 'radius-wide' : props.model
  return plots['./part4-plots/' + stem + '-' + view.value + '.svg']
})
const alt = computed(() => [
  descriptions[view.value],
  'Teal shows ' + (radius ? 'RADIUS RATIO, epoch 67' : 'joint HYBRID, epoch 30') + '.',
  'Black shows the analytical posterior and dashed blue shows M0. Red crosses mark the generating pairs.',
  radius && !wide.value ? 'Teal arrows point to estimated centres beyond the axes.' : '',
].join(' '))
</script>

<template>
  <div class="comparison">
    <div class="views" role="group" aria-label="Compare 90% posterior contours"
      @click.stop @pointerdown.stop @mousedown.prevent @keydown.enter.stop @keydown.space.stop>
      <button v-if="radius" type="button" class="range" :aria-pressed="wide" @click="wide = !wide">
        <svg viewBox="0 0 18 18" width="16" height="16" aria-hidden="true">
          <path :d="wide ? 'M2 7H7V2 M11 16V11H16 M2 2L7 7 M11 11L16 16' : 'M2 7V2H7 M11 16H16V11 M2 2L7 7 M11 11L16 16'"
            fill="none" stroke="currentColor" stroke-width="1.7"/>
        </svg>{{ wide ? 'Reset axes' : 'Full range' }}
      </button>
      <button v-for="(label, key) in views" :key="key" type="button" :aria-pressed="view === key"
        @click="view = key">{{ label }}</button>
    </div>
    <img class="fit-figure" :src="figure" :alt="alt"/>
    <div v-if="view === 'noise'" class="reading">
      <template v-if="radius && !clicks">
        <p>Compared with STRUCTURED, the widths improve but the means get worse. {{ wide ? 'The wider axes show all three estimates.' : 'The arrows point to fitted centres outside the axes.' }}</p>
        <div class="deltas">
          <span>Mean RMSE &nbsp; <b class="rust">0.079 → 0.833</b></span>
          <span>Median radius ratio &nbsp; <b>4.42 → 1.67</b></span>
        </div>
      </template>
      <template v-else-if="radius">
        <p>The covariance improves, but the misplaced centres dominate forward KL.</p>
        <table class="breakdown" aria-label="Average forward KL and its two terms in nats on 4,744 held-out stars">
          <thead>
            <tr><th>4,744 stars</th><th>Mean error</th><th>Covariance error</th><th>Mean KL (nats)</th></tr>
          </thead>
          <tbody>
            <tr><td>STRUCTURED</td><td>0.797</td><td>2.302</td><td>3.099</td></tr>
            <tr><td>RADIUS RATIO</td><td><b class="rust">2,752.677</b></td><td><b>0.399</b></td><td>2,753.076</td></tr>
          </tbody>
        </table>
      </template>
      <template v-else-if="!clicks">
        <p>Adding a bounded covariance to STRUCTURED and <span class="checkpoint">tuning both branches (epoch 30)</span> improves mean accuracy. The 90% regions cover only 45.8% of true pairs.</p>
        <div class="deltas">
          <span>Mean RMSE &nbsp; <b>0.079 → 0.074</b></span>
          <span>Median radius ratio &nbsp; <b>4.42 → 1.64</b></span>
        </div>
      </template>
      <table v-else class="summary" aria-label="Posterior estimates on the same 4,744 held-out validation stars">
        <thead>
          <tr><th>4,744 stars</th><th>Mean RMSE ↓</th><th>Median ρ → 1</th><th>Mean KL (nats) ↓</th><th>90% coverage</th></tr>
        </thead>
        <tbody>
          <tr><td>M0 Gaussian MLP</td><td>0.0980</td><td>3.653</td><td><b>2.926</b></td><td>88.2%</td></tr>
          <tr><td>STRUCTURED</td><td>0.0786</td><td>4.418</td><td>3.099</td><td><b>91.5%</b></td></tr>
          <tr><td>RADIUS RATIO</td><td>0.8334</td><td>1.668</td><td>2,753.076</td><td>1.3%</td></tr>
          <tr class="chosen"><td>HYBRID · joint epoch 30</td><td><b>0.0736</b></td><td><b>1.640</b></td><td>14.182</td><td class="rust">45.8%</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</template>

<style scoped>
.views { position:absolute; top:18px; right:42px; display:flex; align-items:center; gap:8px; }
.views button { font-size:18px; color:var(--quiet); padding:6px 10px; border-bottom:3px solid transparent; }
.views button:hover { color:var(--teal); }
.views button[aria-pressed="true"]:not(.range) { color:var(--teal); border-color:var(--teal); font-weight:600; }
.views .range { display:flex; align-items:center; gap:6px; border-right:1px solid var(--rule); padding:6px 12px 6px 0; font-size:17px; }
.comparison .fit-figure { width:calc(100% + 84px); max-width:none; margin:0 -42px; }
.reading { margin-top:6px; border-top:1px solid var(--rule); }
.reading p { margin:11px 0; }
.deltas { display:flex; justify-content:space-between; font-size:21px; padding-top:5px; }
.reading b, .checkpoint { font-weight:600; color:var(--teal); }
.reading .rust { color:var(--rust); }
.comparison table { font-size:17px; font-variant-numeric:tabular-nums; }
.comparison table th, .comparison table td { text-align:right; font-size:17px; padding:3px 10px; line-height:1.2; }
.comparison table :is(td,th):first-child { text-align:left; }
.comparison table :is(td,th):last-child { padding-right:0; }
.comparison table .chosen { background:#e7f5f2; }
.comparison .breakdown { margin-top:6px; }
.comparison .breakdown th, .comparison .breakdown td { font-size:18px; }
</style>
