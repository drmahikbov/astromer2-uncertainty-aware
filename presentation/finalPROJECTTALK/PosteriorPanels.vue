<script setup>
import stars from './part4-posteriors.json'

const { comparison } = defineProps({ comparison: { type: String, required: true } })
const matched = comparison === 'hybrid'
const compareM0 = comparison === 'structured'
const star = stars[337]
const hybrid = { mean: star.structured.mean, covariance: star.bounded.covariance }
const labels = { mlp: 'M0 Gaussian MLP', structured: 'STRUCTURED', bounded: 'Bounded Evidence', hybrid: 'Estimate (90%)' }
const byNoise = model => [
  [511, 'Low noise · 511', stars[511][model]],
  [1338, 'Medium noise · 1338', stars[1338][model]],
  [579, 'High noise · 579', stars[579][model]],
]
const groups = {
  mlp: byNoise('mlp'),
  structured: byNoise('structured'),
  bounded: [337, 579, 3370].map(id => [id, 'Star ' + id, stars[id].bounded]),
  hybrid: [
    [337, 'STRUCTURED', star.structured],
    [337, 'Bounded Evidence', star.bounded],
    [337, 'HYBRID', hybrid],
  ],
}

// Transform a 90% contour by the Cholesky factor of each saved covariance.
const radius = Math.sqrt(-2 * Math.log(0.1))
function contour({ mean, covariance: C }) {
  const a = Math.sqrt(C[0][0])
  const b = C[1][0] / a
  const c = Math.sqrt(C[1][1] - b*b)
  return Array.from({ length: 128 }, (_, i) => {
    const angle = 2 * Math.PI * i / 128
    const u = radius * Math.cos(angle), v = radius * Math.sin(angle)
    return [mean[0] + a*u, mean[1] + b*u + c*v]
  })
}

// Equal units on both axes. All views of one star share the very same limits.
const panels = groups[comparison].map(([id, title, fit]) => {
  const { exact, theta, mlp } = stars[id]
  const reference = contour(exact), estimate = contour(fit)
  const baseline = compareM0 ? contour(mlp) : []
  const points = [theta, ...reference, ...estimate, ...baseline]
  // Keep the MLP and STRUCTURED panels aligned across the two slides.
  if (comparison === 'mlp') points.push(...contour(stars[id].structured))
  if (matched) points.push(...contour(star.structured), ...contour(star.bounded), ...contour(hybrid))
  const limits = axis => {
    const values = points.map(p => p[axis])
    return [Math.min(...values), Math.max(...values)]
  }
  const [x0, x1] = limits(0), [y0, y1] = limits(1)
  const scale = Math.min(174 / (x1-x0), 128 / (y1-y0))
  const cx = (x0+x1)/2, cy = (y0+y1)/2
  const xy = ([x,y]) => [151 + scale*(x-cx), 103 - scale*(y-cy)]
  const path = points => 'M' + points.map(xy).join('L') + 'Z'
  // Choose evenly spaced tick marks in coefficient units, shared across matched axes.
  function ticks(centre, half, origin, direction) {
    const target = 2 * half / scale / 4
    const exponent = Math.floor(Math.log10(target))
    const unit = 10 ** exponent
    const multiple = [1, 2, 2.5, 5, 10].find(n => n * unit >= target)
    const step = multiple * unit
    const first = Math.ceil((centre - half/scale) / step)
    const last = Math.floor((centre + half/scale) / step)
    const digits = Math.max(1, -exponent + (multiple === 2.5 ? 1 : 0))
    return Array.from({ length: last - first + 1 }, (_, i) => {
      const value = (first + i) * step
      return { pos: origin + direction * scale * (value - centre), label: value.toFixed(digits).replace('-', '−') }
    })
  }
  return {
    id, title, truth: xy(theta), centre: xy(fit.mean),
    m0: compareM0 ? { path: path(baseline), centre: xy(mlp.mean) } : null,
    exact: path(reference), fit: path(estimate), x: ticks(cx,97,151,1), y: ticks(cy,74,103,-1),
  }
})
</script>

<template>
  <div class="panels posterior-plot">
    <div class="key">
      <span>{{ matched ? 'Star 337 · same axes' : '90% credible regions' }}</span>
      <span class="estimate" :class="{ structured: compareM0 }">{{ labels[comparison] }}</span>
      <span class="exact">{{ compareM0 ? 'Analytical' : 'Exact posterior' }}</span>
      <span v-if="compareM0" class="baseline">M0</span>
      <span class="true">× &nbsp;True pair</span>
    </div>
    <div class="charts">
      <svg v-for="p in panels" :key="p.title" viewBox="0 0 272 218" role="img"
        :aria-label="p.title + (compareM0 ? '. STRUCTURED, analytical and M0 posterior contours at 90%.' : '. Estimated and exact 90% contours in the coefficient plane.')">
        <text x="151" y="19" class="title">{{ p.title }}</text>
        <g v-for="tick in p.x" :key="'a'+tick.label" :transform="'translate('+tick.pos+' 0)'">
          <path d="M0 29V177" class="gridline"/>
          <path d="M0 29v4 M0 177v-4" class="tick"/>
          <text y="194">{{ tick.label }}</text>
        </g>
        <g v-for="tick in p.y" :key="'c'+tick.label" :transform="'translate(0 '+tick.pos+')'">
          <path d="M54 0H248" class="gridline"/>
          <path d="M54 0h4 M248 0h-4" class="tick"/>
          <text x="49" y="5" text-anchor="end">{{ tick.label }}</text>
        </g>
        <path d="M54 29H248V177H54Z" stroke="#65747e" stroke-width=".85" fill="none"/>
        <g v-if="p.m0" stroke="#176baa" stroke-width="2">
          <path :d="p.m0.path" stroke-dasharray="6 4" fill="none"/>
          <circle :cx="p.m0.centre[0]" :cy="p.m0.centre[1]" r="2.8" fill="white"/>
        </g>
        <g class="estimate" :class="{ structured: compareM0 }">
          <path :d="p.fit" stroke="currentColor" stroke-width="2.4" fill="currentColor" fill-opacity=".07"/>
          <circle :cx="p.centre[0]" :cy="p.centre[1]" r="2.7" fill="currentColor"/>
        </g>
        <path :d="p.exact" stroke="#14242e" stroke-width="2" fill="none"/>
        <path :transform="'translate('+p.truth+')'" d="M-4 -4L4 4M-4 4L4 -4" stroke="#be2f22" stroke-width="2"/>
        <text x="151" y="213" class="axis">a</text>
        <text x="9" y="108" class="axis">c</text>
      </svg>
    </div>
  </div>
</template>

<style scoped>
.key { display:flex; justify-content:space-between; align-items:center; color:#192733; font-size:18px; margin:0 0 5px; }
.estimate, .baseline { color:#176baa; }
.estimate.structured { color:#007776; }
.exact { color:#14242e; }
.true { color:#be2f22; }
.key .estimate::before, .exact::before, .baseline::before { content:''; display:inline-block; vertical-align:middle; width:24px; border-top:2.5px solid currentColor; margin-right:8px; }
.baseline::before { border-top-style:dashed; }
.charts { display:grid; grid-template-columns:repeat(3,1fr); }
svg { display:block; width:100%; text-anchor:middle; font-size:15px; fill:#192733; }
.gridline { stroke:#dce6eb; stroke-width:.8; }
.tick { stroke:#192733; stroke-width:.9; }
.title { font-size:17px; fill:#14242e; }
.axis { font:italic 19px KaTeX_Math,serif; fill:#14242e; }
</style>
