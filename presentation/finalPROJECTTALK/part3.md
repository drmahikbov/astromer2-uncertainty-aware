---
theme: default
title: Bayesian Inference with ASTROMER
colorSchema: light
transition: none
layout: default
class: astromer-ii enc-intro inference-intro
fonts:
  sans: Inter
  local: [Inter]
---

<div class="enc-intro-copy">
<div class="enc-part">Part III</div>

# Bayesian <br>Inference with <br>ASTROMER

</div>

<svg viewBox="0 0 980 551" class="enc-layers" :class="{ 'enc-animate': active && !isPrintMode && ['slide', 'presenter'].includes($renderContext) }" role="img" aria-label="A light curve with unequal error bars becomes a matrix of features and then a bell-shaped posterior over two coefficients.">
  <g v-once>
    <polyline :points="signal.map(p=>p.xy.join(',')).join(' ')" fill="none" stroke="#007776" opacity=".32"/>
    <g v-for="({xy, error}, i) in signal" :key="i" :transform="'translate(' + xy + ')'" :color="i === 17 ? '#c65520' : '#007776'">
      <path :d="'M-3 -'+error+'h6 M0 -'+error+'V'+error+' M-3 '+error+'h6'" stroke="currentColor" stroke-width="1.4" :opacity="i === 17 ? 1 : .6"/>
      <circle :r="i === 17 ? 6.5 : 3.9" fill="currentColor"/>
      <circle v-if="i === 17" r="10" fill="none" stroke="currentColor" stroke-width="1.4"/>
    </g>
    <g v-for="(plane,k) in planes" :key="k" :style="{ '--delay': (.192 + .85*k) + 's' }">
      <g class="enc-traces">
        <line v-for="([x,y,y2],i) in plane.guides" :key="i" :x1="x" :y1="y" :x2="x" :y2="y2" stroke="#007776" opacity=".14"/>
        <line v-if="k === 0" :x1="plane.focus[0]" :x2="plane.focus[0]" :y1="plane.focus[1]" :y2="signal[17].xy[1]-10" stroke="#c65520" stroke-width="1.75" opacity=".7"/>
      </g>
      <g class="enc-plane">
        <polygon :points="plane.outline" fill="#f2f9f8" fill-opacity=".95" stroke="#7faaa9" stroke-opacity=".35"/>
        <circle v-for="(dot,i) in plane.dots" :key="i" v-bind="dot"/>
        <polyline v-for="(line,i) in plane.contours" :key="i" :points="line" fill="none" stroke="#007776" stroke-width="1.5" opacity=".7"/>
        <circle :cx="plane.focus[0]" :cy="plane.focus[1]" r="6.5" fill="#c65520" stroke="white" stroke-width="1.8"/>
        <circle :cx="plane.focus[0]" :cy="plane.focus[1]" r="10" stroke="#c65520" stroke-width="1.3" fill="none"/>
      </g>
    </g>
  </g>
</svg>

<script setup>
import { useIsSlideActive, useNav } from '@slidev/client'
const active = useIsSlideActive()
const { isPrintMode } = useNav()

// Keep the isometric projection and colours of the Part II opener.
const project = (u, v, y) => [718 + 167*u - 58*v, y + 41*u + 33*v]
const wave = u => Math.sin(2*Math.PI*u)
const signal = Array.from({ length: 35 }, (_, i) => {
  const u = (i - 17) / 17
  return { u, xy: project(u, 0, 436 - 35*wave(u)), error: 7 + 15*Math.sin(1.2*i)**2 }
})
const planes = [301, 160].map((y, k) => {
  const pos = (u,v) => project(u, v, y)
  const outline = [[-1,-1],[1,-1],[1,1],[-1,1]].map(([u,v]) => pos(u,v)).join(' ')
  const guides = signal.filter((_,i) => i%2 === 0).map(({u,xy}) =>
    [xy[0], k ? project(u,0,301)[1] : xy[1], pos(u,0)[1]])
  const dots = []
  for (let j=-8; j<=8; j++) {
    for (let i=-17; i<=17; i++) {
      const u = i/17, v = j/8
      const value = k
        ? Math.exp(-.5*((u/.34)**2 + (v/.4)**2))
        : Math.exp(-5*(v + .57*wave(u))**2)
      const [cx,cy] = pos(u,v)
      dots.push({cx, cy: cy - (k ? 114*value : 0), r: 1.7 + 1.65*value,
        fill: value > .81 ? '#123b58' : '#007776', opacity: .22 + .78*value})
    }
  }
  // The two rings follow the 50% and 90% contours of the illustrative Gaussian.
  const contours = k ? [.5,.9].map(p => {
    const r = Math.sqrt(-2*Math.log(1-p))
    return Array.from({length:101}, (_,i) => {
      const angle = i*Math.PI/50
      return project(.34*r*Math.cos(angle), .4*r*Math.sin(angle), y-114*(1-p))
    }).join(' ')
  }) : []
  return { outline, guides, dots, contours, focus: project(0,0,y - (k ? 114 : 0)) }
})
</script>

<!--
**Notes**

- A good point prediction can hide a large difference in uncertainty. What does the encoder need to remember about each observation to recover the posterior?
- Read the illustration from the bottom up. We measure a light curve with unequal error bars, encode the observations and use their features to estimate a distribution over the signal coefficients.
- The light curve, feature map and Gaussian surface are illustrative. The orange point at the top marks the posterior mode.
-->

---
theme: default
title: Uncertainty-aware representations for Bayesian inference
colorSchema: light
transition: none
layout: default
class: a3 curve-encoder
fonts:
  sans: Inter
  local: [Inter]
---

# From a light curve to contextual vectors

For one star, we record 200 observations. Each row of $X$ is a triplet $(t_i, y_i, \sigma_i)$.

<div class="flow">
<div class="observations">
<div class="shape">

$X \in \mathbb R^{200 \times 3}$

</div>
<div class="fields"><span>Time</span><span>Magnitude</span><span>Error</span></div>
<div class="matrix">
  <div v-for="(i, row) in indices" :key="row" class="observation">
    <span v-for="j in 3" :key="j">{{ i ? curve[i - 1][j - 1] : '⋮' }}</span>
  </div>
</div>
</div>
<div class="encoder">
  <div class="box">
    <b>ASTROMER 2</b>
    <!-- <span>M0 encoder</span> -->
  </div>
  <div class="channels">Time and magnitude only</div>
</div>
<div class="vectors">
<div class="shape">

$H^\top \in \mathbb R^{200 \times 256}$

</div>
<div class="fields">256 features per observation</div>
<div class="matrix">
  <div v-for="(i, row) in indices" :key="row" class="vector">
    <template v-if="i">
      <span class="symbol">h<sub>{{ i }}</sub></span>
      <svg viewBox="0 0 196 20" role="img" :aria-label="'First eight and last four features of observation ' + i">
        <rect v-for="(v, j) in features[i]" :key="j" :x="14 * (j < 8 ? j : j + 2)" width="12" height="20" rx="1" fill="#007776" :opacity="0.1 + 0.9 * (v + 1.5) / 2.5">
          <title>Feature {{ j < 8 ? j + 1 : j + 245 }} = {{ v }}</title>
        </rect>
        <text x="125" y="15" text-anchor="middle" fill="#34556b">⋯</text>
      </svg>
    </template>
    <span v-else>⋮</span>
  </div>
</div>
</div>
</div>

Each vector $\mathbf h_i$ describes observation $i$ in the context of the entire light curve.

<v-click>

**Changing only the reported errors leaves all 200 vectors unchanged in M0.**

</v-click>

<script setup>
import data from './part-2/data/curve.csv?raw'
const curve = data.trim().split('\n').slice(1).map(row => row.split(',').map(v => Number(v).toFixed(3)))
const indices = [1, 2, null, 100, null, 200]
// M0 block 6, curve 1338. Features 1–8 and 253–256 in the same order as the input rows.
const features = {
  1:   [-0.520, -1.137, 0.296, -0.009, -0.092, 0.174, 0.760, -0.129, -0.312, -1.456, -0.347, 0.039],
  2:   [-0.448, -1.108, 0.265, -0.042, -0.127, 0.186, 0.688, -0.145, -0.258, -1.451, -0.322, 0.078],
  100: [-0.478, -1.090, 0.100, -0.121,  0.080, 0.176, 0.328, -0.207, -0.171, -1.346, -0.159, 0.423],
  200: [-0.507, -1.003, 0.205,  0.038, -0.206, 0.141, 0.936, -0.151, -0.175, -1.420, -0.241, 0.043],
}
</script>

<style>
.slidev-layout.curve-encoder { padding: 38px 46px; font: 20px/1.4 Inter, sans-serif; color: #18384c; letter-spacing: 0; }
.curve-encoder h1 { margin: 0 0 15px; color: #123b58; font-size: 36px; font-weight: 650; line-height: 1.15; letter-spacing: -.035em; }
.curve-encoder p { margin: 12px 0; opacity: 1; line-height: 1.4; }
.curve-encoder strong { color: #006e70; font-weight: 600; }
.flow { display: grid; grid-template-columns: 1fr 246px 1fr; align-items: center; text-align: center; margin: 21px 0 22px; }
.shape { font-size: 21px; color: #123b58; }
.vectors .shape { color: #006e70; }
.fields { margin: 9px 0 5px; font-size: 16px; color: #34556b; font-weight: 600; }
.observations .fields, .observation { display: grid; grid-template-columns: 1fr 1.2fr 1fr; }
.observations .fields span:last-child, .observation span:last-child { color: #b74817; }
.matrix { position: relative; font-size: 18px; font-variant-numeric: tabular-nums; }
.matrix::before, .matrix::after { content: ''; position: absolute; inset: 0 auto 0 0; width: 8px; border: 1.8px solid #7893a3; border-right: 0; }
.matrix::after { left: auto; right: 0; transform: scaleX(-1); }
.observation, .vector { height: 28px; align-items: center; }
.observation span:last-child { background: #fcf0e8; line-height: 28px; margin: 0 7px; }
.vector { display: flex; justify-content: center; padding: 0 12px; }
.vector svg { flex: 1; min-width: 0; }
.symbol { width: 48px; font: bold 21px KaTeX_Main, serif; text-align: left; padding-left: 4px; }
.symbol sub { font-size: 14px; font-weight: 400; }
.encoder { position: relative; top: 35px; }
.box { display: flex; flex-direction: column; justify-content: center; width: 154px; height: 104px; margin: auto; border-radius: 7px; background: #123b58; color: white; }
.box b { font-size: 20px; font-weight: 600; }
.box span { font-size: 17px; color: #d2e5ed; margin-top: 5px; }
.box::before, .box::after { content: ''; position: absolute; top: calc(50% - 6px); left: 6px; width: 34px; height: 12px; background: #34556b; clip-path: polygon(0 42%, 70% 42%, 70% 0, 100% 50%, 70% 100%, 70% 58%, 0 58%); }
.box::after { left: auto; right: 6px; }
.channels { position: absolute; top: calc(100% + 10px); width: 100%; font-size: 16px; color: #34556b; }
</style>

<!--
**Notes**

- Follow the first row. At time 0.213 we measured a magnitude of 1.682 with a reported standard deviation of 0.121. The numbers come from the simulated star we will revisit in the posterior comparison.
- Each row is one observation in time order. Part II wrote the output vectors as columns of H. We transpose H here so each output row lines up with the same observation in X.
- The baseline M0 uses centred times and magnitudes. Each vector in the final layer can draw on the full sequence. We show the first eight and last four of its 256 features. Darker teal indicates a larger value on a common scale from −1.5 to 1. Pooling comes later.
- [click] Hold times and magnitudes fixed and change only the orange column. What could we change in the encoder to make those error bars count?

**Sources**

- Input rows from part-2/data/curve.csv, validation curve 1338, rounded to three decimals.
- Output rows from representations/periodic_v1/M0/evidence/full/npe_val/embeddings.npy, curve 1338, block 6. The feature values are rounded to three decimals.
- lightcurve_npe/encoder/extractor.py, extract. src/layers/encoders.py, Encoder.input_format and Encoder.call. weights/astromer_v2/macho/config.toml.
-->

---
layout: default
class: a3 p0-variants
---

# One pretrained encoder, two simulators

Each variant starts from a copy of P0, pretrained on MACHO light curves.

<SimulatorBranches />

<v-click>

**M1-STOCHASTIC-SIGMA** uses error bars in both the embedding and the loss.

</v-click>

<script setup>
import SimulatorBranches from './SimulatorBranches.vue'
</script>

<style>
.slidev-layout.a3.p0-variants { padding: 38px 48px; font: 20px/1.4 Inter, sans-serif; color: #18384c; letter-spacing: 0; }
.p0-variants h1 { margin: 0 0 16px; color: #123b58; font-size: 36px; font-weight: 650; line-height: 1.15; letter-spacing: -.035em; }
.p0-variants p { margin: 14px 0; line-height: 1.4; opacity: 1; }
.p0-variants strong { color: #006e70; font-weight: 600; }
</style>

<!--
**Notes**

- Read from left to right. The lock marks the original pretrained checkpoint. Each variant fine-tunes its own copy of P0 on light curves generated by the corresponding simulator.
- The simple periodic signal repeats with a fixed period. M0 uses time and magnitude, M1 embeds the reported error and M2 gates attention values.
- The stochastic simulator models long-period stellar variability. Its oscillations lose coherence over time. M0-STOCHASTIC uses the conventional encoder and an unweighted reconstruction loss.
- [click] M1-STOCHASTIC-SIGMA adds a learned projection of the log error and weights reconstruction errors by normalised inverse uncertainty. The two small waveforms illustrate the signal types.
- For posterior estimation, we freeze the fine-tuned encoder and train the posterior network separately. We will look first at the embedding used by M1.

**Sources**

- Project README and notebooks 05_finetuning.ipynb and 10_finetune_variants.ipynb, independent initialisation from P0.
- lightcurve_npe/simulators/periodic.py and stochastic_lpv.py, generative models.
- experiments/stochastic_lpv/README.md and finetune.py, stochastic variant names and training objectives.
-->

---
layout: default
class: astromer-ii enc-block arch-m1
---

# M1 adds uncertainty to the input embedding

<div class="enc-architecture">
<AstromerBlock variant="M1" />
<div class="enc-algebra">
<div class="enc-input enc-highlight">

$\color{#687b89}\mathbf h_i^{(0)}=E(x_i)+\mathbf p_i{\color{#c41e32}{}+W_\sigma\log\!\left(\frac{\sigma_i}{\sigma_{\rm ref}}\right)}$

</div>
<div>

$\mathbf o_i^{(\ell)}=\sum_j\alpha_{ij}^{(\ell)}\mathbf v_j^{(\ell)}$

</div>
<div>

$\tilde{\mathbf h}_i^{(\ell)}=\mathrm{LN}_1\!\left(\mathbf h_i^{(\ell)}+W_O\mathbf o_i^{(\ell)}\right)$

</div>
<div>

$\mathrm{FFN}(\mathbf h)=W_2\,\sigma(W_1\mathbf h+\mathbf b_1)+\mathbf b_2$

</div>
<div>

$\mathbf h_i^{(\ell+1)}=\mathrm{LN}_2\!\left(\tilde{\mathbf h}_i^{(\ell)}+\mathrm{FFN}\bigl(\tilde{\mathbf h}_i^{(\ell)}\bigr)\right)$

</div>
<div>

$H^{(L)}=[\mathbf h_1^{(L)},\ldots,\mathbf h_5^{(L)}]\in\mathbb R^{d\times5}$

</div>
</div>
</div>

<script setup>
import AstromerBlock from './AstromerBlock.vue'
</script>

<!--
**Notes**

- This is the architecture from Part II, now illustrated with five observations. The full window contains 200. E encodes the centred magnitude and the position vector encodes the centred time.
- Follow the red term before the first block. A learned projection maps the log of the reported standard deviation relative to one magnitude into the embedding. Each of the 256 coordinates has its own weight.
- Self-attention uses the usual formula. The σ in the feed-forward network denotes an activation function.

**Sources**

- Part II, “From Attention to Transformers”. Project file lightcurve_npe/encoder/variants/uncertainty_embedding.py, UncertaintyEmbeddingEncoder.input_format.
-->

---
layout: default
class: astromer-ii enc-block arch-m2
---

# M2 applies Bayesian gating to attention values

<div class="enc-architecture">
<AstromerBlock variant="M2" />
<div class="enc-algebra">
<div class="enc-input">

$\mathbf h_i^{(0)}=E(x_i)+\mathbf p_i$

</div>
<div class="enc-highlight">

$\color{#687b89}\mathbf o_i^{(\ell)}=\sum_j\alpha_{ij}^{(\ell)}\,{\color{#c41e32}\frac{\tau^2}{\tau^2+\sigma_j^2}}\,\mathbf v_j^{(\ell)}$

</div>
<div>

$\tilde{\mathbf h}_i^{(\ell)}=\mathrm{LN}_1\!\left(\mathbf h_i^{(\ell)}+W_O\mathbf o_i^{(\ell)}\right)$

</div>
<div>

$\mathrm{FFN}(\mathbf h)=W_2\,\sigma(W_1\mathbf h+\mathbf b_1)+\mathbf b_2$

</div>
<div>

$\mathbf h_i^{(\ell+1)}=\mathrm{LN}_2\!\left(\tilde{\mathbf h}_i^{(\ell)}+\mathrm{FFN}\bigl(\tilde{\mathbf h}_i^{(\ell)}\bigr)\right)$

</div>
<div>

$H^{(L)}=[\mathbf h_1^{(L)},\ldots,\mathbf h_5^{(L)}]\in\mathbb R^{d\times5}$

</div>
</div>
</div>

<script setup>
import AstromerBlock from './AstromerBlock.vue'
</script>

<!--
**Notes**

- M2 starts from the original embedding. Compare the same five positions and follow the red factor inside self-attention.
- In each head, the gate scales the value from source observation j before the sum. The attention weights still come from the usual softmax. We do not renormalise the gated contributions.
- Each head in each layer learns its own positive τ. We suppress the head and layer indices on τ for readability. The σ in the feed-forward equation is the activation function.

**Sources**

- Part II, “From Attention to Transformers”. Project notebook 10_finetune_variants.ipynb, Bayesian value gating.
-->

---
layout: default
class: a3 demo
---

# M2 reduces a noisy point’s contribution

With the attention weight fixed, how much of the original value passes through?

<div class="interactive">
<div>
<svg viewBox="0 0 510 270" width="100%" role="img" aria-label="The gate falls from one toward zero as measurement error increases. The dot tracks the chosen measurement.">
  <g v-for="pct in [0,25,50,75,100]" :key="pct">
    <line x1="60" x2="489" :y1="216-1.94*pct" :y2="216-1.94*pct" stroke="#d5e1e8"/>
    <text x="50" :y="221-1.94*pct" text-anchor="end" fill="#3e5c70" style="font-size:15px !important">{{ pct }}%</text>
  </g>
  <text x="61" y="14" fill="#123b58" style="font-size:15px !important">Value retained</text>
  <g v-for="x in [0,1,2,3,4]" :key="x">
    <text :x="60+107.25*x" y="236" text-anchor="middle" style="font-size:15px !important" fill="#3e5c70">{{ x }}</text>
  </g>
  <text x="275" y="263" style="font-size:16px !important" text-anchor="middle" fill="#123b58">Reported error (magnitudes)</text>
  <polyline :points="curve" fill="none" stroke="#007776" stroke-width="3.4" stroke-linecap="round"/>
  <line :x1="xPoint" :x2="xPoint" :y1="yPoint" y2="216" stroke="#b74817" stroke-width="1.5" stroke-dasharray="5 4"/>
  <circle :cx="xPoint" :cy="yPoint" r="6.6" fill="#b74817" stroke="white" stroke-width="2"/>
</svg>
</div>
<div class="controls" @click.stop @pointerdown.stop="stopDemo" @input="stopDemo" @keydown.stop @touchstart.stop>
  <label>Reported error <output>{{ sigma.toFixed(2) }}</output>
    <input v-model.number="sigma" type="range" min="0.1" max="4" step="0.01" aria-label="Reported error in magnitudes" />
  </label>
  <label>Head scale <output>{{ tau.toFixed(2) }}</output>
    <input v-model.number="tau" type="range" min="0.1" max="3" step="0.01" aria-label="Head scale in magnitudes" />
  </label>
  <div class="answer"><b>{{ (100*gate).toFixed(1) }}%</b> retained</div>
</div>
</div>

<div class="numerical">A contribution of <b>−0.30</b> becomes <strong>{{ (-0.30*gate).toFixed(3).replace('-', '−') }}</strong>.</div>

<script setup>
import { ref, computed, watch } from 'vue'
import { useIsSlideActive, useNav } from '@slidev/client'

// Each [reported error, head scale] pair changes just one slider from the previous pair.
const stops = [[2, 1], [1, 1], [1, 2], [2, 2]]
const sigma = ref(stops[0][0])
const tau = ref(stops[0][1])
const active = useIsSlideActive()
const { isPrintMode } = useNav()
const live = computed(() => active.value && !isPrintMode.value && ['slide', 'presenter'].includes($renderContext.value))
let frame
function stopDemo() {
  cancelAnimationFrame(frame)
}

watch(live, (playing, _, onCleanup) => {
  if (!playing) return
  const hold = 1500
  const move = 2500
  const duration = hold + move
  const start = performance.now()
  function animate(now) {
    const elapsed = Math.max(0, now - start)
    const index = Math.floor(elapsed / duration) % stops.length
    const from = stops[index]
    const to = stops[(index + 1) % stops.length]
    const t = Math.max(0, (elapsed % duration - hold) / move)
    const ease = t * t * (3 - 2 * t)
    const interpolate = i => Math.round((from[i] + (to[i] - from[i]) * ease) * 100) / 100
    sigma.value = interpolate(0)
    tau.value = interpolate(1)
    frame = requestAnimationFrame(animate)
  }
  animate(start)
  onCleanup(stopDemo)
}, { immediate: true })

const keep = s => 1 / (1 + (s / tau.value) ** 2)
const gate = computed(() => keep(sigma.value))
const xPoint = computed(() => 60 + 107.25 * sigma.value)
const yPoint = computed(() => 216 - 194 * gate.value)
const curve = computed(() => Array.from({ length: 201 }, (_, i) =>
  (60 + 429 * i / 200) + ',' + (216 - 194 * keep(i / 50))
).join(' '))
</script>

<style>
.slidev-layout.a3 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a3 h1 { font-weight: 650; font-size: 36px; line-height: 1.15; letter-spacing: -.035em; color: #123b58; margin: 0 0 18px; }
.a3 p { line-height: 1.4; opacity: 1; margin: 14px 0; }
.a3 strong { color: #006e70; font-weight: 600; }
.a3.demo .interactive { display:grid; grid-template-columns: 1.8fr 1fr; gap: 38px; align-items:center; margin: 17px 0 18px; }
.a3.demo .controls label { display:block; margin: 0 0 18px; font-size: 18px; }
.a3.demo .controls output { float: right; font-weight:600; font-variant-numeric:tabular-nums; }
.a3.demo input { width:100%; display:block; margin-top: 9px; accent-color:#007776; cursor:pointer; }
.a3.demo .answer { font-size:19px; color:#34556b; }
.a3.demo .answer b { color:#b74817; font-size:34px; font-weight:600; font-variant-numeric:tabular-nums; }
.a3.demo .numerical { margin-top:13px; font-size:21px; }
</style>

<!--
**Notes**

- For example, take an attention weight of 0.3 and a value coordinate of −1. Their product gives the ungated contribution of −0.30.
- The orange dot starts at an error twice the head scale. The gate keeps 20%, so the contribution becomes −0.06. Both controls use magnitude units.
- The sliders move automatically. First the reported error falls to 1 while the head scale stays at 1. The gate now keeps 50%. Then the head scale rises to 2, so the same observation retains 80% of its value.
- The error rises to 2 and the head scale returns to 1. The sequence repeats every 16 seconds. Moving a slider pauses autoplay until we revisit the slide.
- During inference each head has a fixed learned scale. The second slider compares how different heads would treat the same observation.
- The extra scale is specific to each of the 24 heads across the six blocks. The demonstration isolates one value contribution with all other quantities fixed.


**Sources**

- Notebook 10_finetune_variants_ready.ipynb, section 5. The live graph evaluates the implemented gate. The attention weight and value coordinate are illustrative.
-->

---
layout: default
class: astromer-ii enc-simulators
---

# <span>One pretrained encoder,</span> two simulators

Each variant starts from a copy of P0, pretrained on MACHO light curves.

<SimulatorBranches focus-simulators />

**M1-STOCHASTIC-SIGMA** uses error bars in both the embedding and the loss.

<script setup>
import SimulatorBranches from './SimulatorBranches.vue'
</script>

<style>
.slidev-layout.astromer-ii.enc-simulators { font-size: 21px; }
.astromer-ii.enc-simulators h1 { color: #006e70; }
.astromer-ii.enc-simulators h1 span,
.astromer-ii.enc-simulators p,
.astromer-ii.enc-simulators strong { color: #85898d; }
</style>

<!--
**Notes**

- Both simulators produce noisy light curves. The simple periodic signal repeats exactly, while the stochastic oscillations lose coherence over time.
- We start with the periodic simulator because we can calculate the exact posterior for each star and use it to evaluate the network.

**Sources**

- lightcurve_npe/simulators/periodic.py and stochastic_lpv.py. The two traces are schematic.
-->
