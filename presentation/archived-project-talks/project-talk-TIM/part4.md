---
theme: default
title: Evaluating Posterior Estimates
colorSchema: light
transition: none
layout: default
class: astromer-ii enc-intro results-intro
fonts:
  sans: Inter
  local: [Inter]
---

<div class="enc-intro-copy">
<div class="enc-part">Part IV</div>

# Evaluating <br>Posterior <br>Estimates

</div>

<svg viewBox="0 0 980 551" class="enc-layers" :class="{ 'enc-animate': active && !isPrintMode && ['slide', 'presenter'].includes($renderContext) }" role="img" aria-label="A dotted surface projects onto M0’s teal 90% credible region for star 1338. The smaller navy outline is the exact 90% region. Both contain the orange point marking the true coefficients.">
  <g v-once>
    <g class="enc-plane" style="--delay: 0s">
      <circle v-for="(dot,i) in dots" :key="i" v-bind="dot"/>
      <path :d="upper" fill="none" stroke="#007776" stroke-width="1.6" opacity=".8"/>
    </g>
    <g stroke="#007776" opacity=".23" stroke-width="1.2">
      <line v-for="([x,y],i) in guides" :key="i" class="drop" :x1="x" :x2="x" :y1="y" :y2="y+gap" pathLength="1"/>
    </g>
    <path class="region estimate" :d="estimate" pathLength="1" fill="#007776" fill-opacity=".06" stroke="#007776" stroke-width="2.6"/>
    <path class="region reference" :d="reference" pathLength="1" fill="#123b58" fill-opacity=".12" stroke="#123b58" stroke-width="2.8"/>
    <circle :cx="truth[0]" :cy="truth[1]" r="6.8" fill="#c65520" stroke="white" stroke-width="1.8"/>
  </g>
</svg>

<script setup>
import { useIsSlideActive, useNav } from '@slidev/client'
const active = useIsSlideActive()
const { isPrintMode } = useNav()

// Curve 1338, using the same 90% ellipse vectors as the individual-star comparison.
const full = [-.6394, 1.7096, .24977, .10145, 0, .13266]
const exact = [-.63980868, 1.69230165, .03616199, -.00042355, 0, .03589135]
const gap = 185
const project = (a,c,height=0) => [688+850*(a-full[0]), 386-618*(c-full[1])-height]
const truth = project(-.65731145, 1.7099539)
function point(e,u,v,height=0) {
  return project(e[0]+e[2]*u+e[4]*v, e[1]+e[3]*u+e[5]*v, height)
}
function ring(e, height, count) {
  return Array.from({length:count}, (_,i) => {
    const t = 2*Math.PI*i/count
    return point(e,Math.cos(t),Math.sin(t),height)
  })
}
const outline = (e,height=0) => 'M'+ring(e,height,160).join('L')+'Z'
const upper = outline(full,gap)
const estimate = outline(full)
const reference = outline(exact)
const guides = ring(full,gap,18)

// At the 90% contour of a bivariate Gaussian, density is one tenth of its peak.
const dots = []
for (let j=12; j>=-12; j--) {
  for (let i=-24; i<=24; i++) {
    const u = i/19, v = j/10
    const r2 = u*u + v*v
    if (r2 > 1.55) continue
    const density = .1**r2
    const [cx,cy] = point(full,u,v,gap + 155*(density-.1))
    dots.push({cx, cy, r: 1.9+1.7*density, fill: density>.74 ? '#123b58' : '#007776', opacity: .15+.85*Math.sqrt(density)})
  }
}
</script>

<style>
@media screen and (prefers-reduced-motion: no-preference) {
  .enc-animate .drop, .enc-animate .region {
    stroke-dasharray: 1 1;
    animation: trace-region .95s ease-in-out 1.25s both;
  }
  .enc-animate .drop { animation-duration: .65s; animation-delay: .8s; }
  .enc-animate .reference { animation-duration: .7s; animation-delay: 1.9s; }
}
@keyframes trace-region {
  from { stroke-dashoffset: 1; fill-opacity: 0; }
  to { stroke-dashoffset: 0; }
}
</style>

<!--
**Notes**

- Return to star 1338. The upper surface illustrates the Gaussian estimate from M0. Its teal 90% contour projects onto the coefficient plane. The smaller navy contour shows the exact 90% region.
- Both regions include the true sine and cosine coefficients in orange. How close is the estimate across the full set of validation stars?

**Sources**

- Notebook 11_posterior_evaluation.ipynb, show_posteriors. The M0 outline is digitised from the saved figure for illustration. The exact contour and true coefficients match the individual-star comparison later in this section.
-->

---
layout: default
class: astromer-ii enc-training
clicks: 3
---

# How do we train the posterior estimator?

<div v-if="$clicks < 2">

The network estimates the posterior of $\boldsymbol\theta$ given the summary $S=(\mathbf z,\widetilde M(X))$.

<div class="npe-loss npe-goal">

**Expected KL divergence**

<div v-if="$clicks === 0">

$$
\mathbb E_X\,D_{\rm KL}\!\left(p(\boldsymbol\theta\mid X)\,\Vert\,q_\phi(\boldsymbol\theta\mid S)\right)
$$

</div>
<div v-else>

$$
\mathbb E_X\,D_{\rm KL}\!\left(p(\boldsymbol\theta\mid X)\,\Vert\,q_\phi(\boldsymbol\theta\mid S)\right)
=\mathcal L-\underbrace{\mathcal H(\boldsymbol\theta\mid X)}_{\text{constant}}
$$

</div>
</div>
</div>
<div v-else>

We draw stellar parameters $\boldsymbol\theta$ from the prior $\pi$ and simulate a light curve $X$.

</div>

<div v-if="$clicks === 0" class="npe-question">

<div class="npe-decomposition">

$$
=\quad
\underbrace{I(\boldsymbol\theta;X\mid S)}_{\text{information lost in the summary}}
\quad+\quad
\underbrace{\mathbb E_S\,D_{\rm KL}\!\left(p(\boldsymbol\theta\mid S)\,\Vert\,q_\phi(\boldsymbol\theta\mid S)\right)}_{\text{estimation error given the summary}}
$$

</div>

How can we **minimise this error** without computing the exact posterior?

</div>
<div v-else class="npe-loss" :class="{ 'plain-objective': $clicks === 1 }">

**Population objective · expected negative log-likelihood**

$$
\def\param#1{\textcolor{##c41e32}{#1}}
\mathcal L(\param\phi,\param\gamma;\psi^\star)
= -\mathop{\mathbb E}\limits_{\substack{
  \boldsymbol\theta\sim\pi(\boldsymbol\theta)\\
  X\sim\param{p_{\rm sim}}(X\mid\boldsymbol\theta)
}}
\!\left[\log q_{\param\phi}\!\left(\boldsymbol\theta\mid A_{\param\gamma}(R_{\psi^\star}(X)),\widetilde M(X)\right)\right]
$$

</div>

<div v-if="$clicks === 2">

We estimate the posterior of $\boldsymbol\theta$. We **minimise the loss** over $\textcolor{#c41e32}{\gamma}$ and $\textcolor{#c41e32}{\phi}$ only.

<div class="npe-roles">

**Layer mixing**

The scores $\textcolor{#c41e32}{\gamma}$ set the mix of frozen layer summaries $R_{\psi^\star}(X)$ in $\mathbf z$.

**Posterior**

The network with weights $\textcolor{#c41e32}{\phi}$ uses $\mathbf z$ and the standardised curve means $\widetilde M(X)$ to estimate the posterior of $\boldsymbol\theta$.

</div>
</div>
<div v-else-if="$clicks >= 3" class="npe-loss npe-mc">

**Monte Carlo estimator**

$$
\def\param#1{\textcolor{##c41e32}{#1}}
\widehat{\mathcal L}_N(\param\phi,\param\gamma;\psi^\star)
= -\frac{1}{N}\sum_{j=1}^{N}
\log q_{\param\phi}\!\left(\boldsymbol\theta_j\mid A_{\param\gamma}(R_{\psi^\star}(X_j)),\widetilde M(X_j)\right)
$$

</div>

<style>
.enc-training .npe-loss {
  margin: 32px 0 16px;
  height: 132px;
  text-align: center;
}
.enc-training .npe-loss :deep(.katex-display) { font-size: 24.5px; margin: 24px 0 0; }
/* Keep the stellar parameter vector blue while the training highlights wait for click 2. */
.enc-training :deep(.katex-html .boldsymbol) { color: #0864ce; }
.enc-training .plain-objective :deep(.katex-html span:not(.boldsymbol)) { color: inherit !important; }
.enc-training .npe-roles {
  display: grid;
  grid-template-columns: 162px 1fr;
  row-gap: 16px;
  margin-top: 25px;
  padding-top: 20px;
  border-top: 1px solid #cad9e1;
}
.slidev-layout.enc-training .npe-roles p { margin: 0; }
.enc-training .npe-mc,
.enc-training .plain-objective {
  height: auto;
  margin-top: 0;
  padding-top: 24px;
  border-top: 1px solid #cad9e1;
}
.enc-training .npe-goal :deep(.katex-display) { font-size: 23px; }
.enc-training .npe-decomposition :deep(.katex-display) { color: #87919a; font-size: 19px; margin: 0 0 36px; }
.enc-training .npe-question { text-align: center; }
</style>

<!--
**Notes**

- We want the posterior inferred from the summary S to be close to the true posterior given the full light curve X. We measure the discrepancy by the forward KL divergence, averaged over light curves.
- The grey line splits that error by inserting p(θ given S) into the log ratio. Since S is a deterministic summary of X, the first term is the conditional mutual information. It vanishes exactly when S is Bayesian sufficient. The second term measures how closely the estimator matches the posterior given S.
- [click] Expand the KL divergence as the expected log ratio of p to q. The log p term gives minus the conditional entropy of θ given X, which is constant with respect to the trainable weights. The remaining term is the expected negative log-likelihood. We can estimate it by drawing parameters from the prior and light curves from the simulator.
- [click] The blue θ describes the star. We want its posterior given the light curve. The simulator p_sim generates X conditional on θ. Only the layer scores γ and the posterior network weights φ receive training updates. The encoder weights ψ⋆ stay frozen.
- R contains seven time-averaged representations, one from the initial embedding and one from each of six transformer blocks. A softmax over the scores γ combines them into the vector z. The network with weights φ also receives the mean time and magnitude, standardised using the training set.
- [click] Replace the expectation by an average over N independently simulated stars. Each term scores the parameters θⱼ that generated the matching curve Xⱼ. We used 50,000 stars for the full training run.
- The exact posterior is reserved for evaluation. The periodic simulator gives us an example where we can calculate it directly.

**Sources**

- Notebook 08_gamma_training.ipynb, Joint optimisation of gamma aggregation and NPE. Notebook 11_posterior_evaluation.ipynb, rows and fit_full.
- lightcurve_npe/posterior/aggregator.py, GammaAggregator, and lightcurve_npe/posterior/gaussian.py, GaussianNPE.forward and loss.
-->

---
layout: default
class: astromer-ii enc-periodic
---

<div class="periodic-model">
<div>

# The periodic simulator

<div v-if="$clicks === 0">

$$
y_i=a\sin(\omega t_i)+c\cos(\omega t_i)+\sigma_i\epsilon_i.
$$

</div>
<div v-else>

$$
y_i={\color{#c41e32}a}\sin(\omega t_i)+{\color{#c41e32}c}\cos(\omega t_i)+\sigma_i\epsilon_i.
$$

</div>
</div>
<svg viewBox="0 0 280 120" role="img" aria-label="First two periods of star 1338. The teal sinusoid gives the true signal. The orange points show the measured magnitudes with one-standard-deviation error bars.">
  <g v-once>
    <path d="M23 5V96H267 M23 50H267" fill="none" stroke="#cad9e1" />
    <g fill="#425f73" text-anchor="middle" font-size="14px">
      <text x="9" y="51" font-style="italic">y</text>
      <text x="23" y="113">0</text>
      <text x="145" y="113">10</text>
      <text x="267" y="113">20</text>
      <text x="276" y="97" font-style="italic">t</text>
    </g>
    <polyline :points="signal" fill="none" stroke="#007776" stroke-width="2.4" />
    <g v-for="([t,y,s],i) in observations" :key="i" :transform="'translate('+x(t)+' '+vertical(y)+')'">
      <path :d="'M-2 -'+s+'h4 M0 -'+s+'V'+s+' M-2 '+s+'h4'" stroke="#b74817" fill="none" stroke-width="1.2" />
      <circle r="2.3" fill="#b74817" stroke="white" stroke-width=".6" />
    </g>
  </g>
</svg>
</div>

<div v-click="1">

Although the signal is nonlinear in time, it is **linear in the unknown parameters**.

</div>
<div v-click="2" class="periodic-step">

Therefore,

$$
\mathbf y=F{\color{#c41e32}\theta}+\epsilon,\quad {\color{#c41e32}\theta}\sim\mathcal N(0,I).
$$

</div>
<div v-click="3" class="periodic-step exact-posterior">

The exact posterior is

$$
\begin{aligned}
C^{\star} &= \left(I+F^{\top}{\color{#c41e32}\Sigma}^{-1}F\right)^{-1},\\
\mu^{\star} &= C^{\star}F^{\top}{\color{#c41e32}\Sigma}^{-1}{\color{#c41e32}\mathbf y}.
\end{aligned}
$$

</div>
<div v-click="3" class="periodic-takeaway">

This gives us the **ground truth** against which we can evaluate every subsequent architecture.

</div>

<script setup>
import curve from './part-2/data/curve.csv?raw'
// Curve 1338, shown over its first two periods.
const x = t => 23 + 12.2*t
const vertical = y => 50 - 17*y
const observations = curve.trim().split('\n').slice(1)
  .map(row => row.split(',').map(Number))
  .filter(([t]) => t <= 20)
  .map(([t,y,s]) => [t,y,17*s])
const signal = Array.from({length: 201}, (_,i) => {
  const t = i/10, phase = 2*Math.PI*t/10
  return [x(t),vertical(-.65731145*Math.sin(phase) + 1.7099539*Math.cos(phase))]
}).join(' ')
</script>

<style>
.enc-periodic .periodic-model {
  display: grid;
  grid-template-columns: 1fr 300px;
  align-items: center;
  margin-bottom: 24px;
}
.enc-periodic .periodic-model svg { width: 100%; }
.slidev-layout.enc-periodic p { margin: 0; }
.slidev-layout.enc-periodic :deep(.katex-display) {
  font-size: 25px;
  margin: 0;
}
.enc-periodic .periodic-model :deep(.katex-display) { font-size: 27px; }
.slidev-layout.enc-periodic :deep(.katex-display > .katex) { text-align: left; }
.enc-periodic .periodic-step {
  display: grid;
  grid-template-columns: 245px 1fr;
  align-items: center;
  margin-top: 28px;
}
.enc-periodic .periodic-takeaway {
  margin-top: 35px;
  font-size: 19px;
  letter-spacing: -.012em;
  text-wrap: balance;
}
</style>

<!--
**Notes**

- The plot shows the first two periods of star 1338. The teal curve is the underlying signal. Each orange point is a measurement with error bar σᵢ. We draw the εᵢ independently from a standard normal distribution.
- [click] The frequency ω is known. At each observation time the sine and cosine are fixed numbers. Only their coefficients a and c are unknown.
- [click] Stack all 200 measurements into y. Each row of F contains the sine and cosine at that time. The parameter vector θ = (a, c)ᵀ has a standard Gaussian prior. The noise vector ε contains the scaled errors σᵢεᵢ, so its covariance Σ is diagonal with entries σᵢ².
- [click] The exact posterior is Gaussian with covariance C⋆ and mean μ⋆. The observation times and error bars determine C⋆. The magnitudes also enter μ⋆. We can compare each architecture’s estimated posterior with this reference for the same simulated star.

**Sources**

- lightcurve_npe/simulators/periodic.py, PeriodicSimulator.signal, log_likelihood and reference_posterior. Notebook 02_dataset_generation.ipynb uses the default prior and period.
- part-2/data/curve.csv and validation curve 1338 in my-notebooks/data/synthetic/npe_val.npz.
-->

---
layout: default
class: astromer-ii enc-family
---

# How expressive should our estimator be?

<div class="families">
<div>

**Learn a transformation**

<svg viewBox="0 0 390 170" class="enc-diagram posterior-plot" role="img" aria-label="Conceptual example. A learned transport bends circular Gaussian contours into curved contours.">
  <g v-for="r in [54,40,26,12]" :key="r" stroke-width="1.9">
    <circle cx="74" cy="69" :r="r" stroke="#527c99" fill="#176baa" fill-opacity=".06"/>
    <path :d="transport(r)" stroke="#007776" fill="#007776" fill-opacity=".08"/>
  </g>
  <path d="M152 69H221L211 61M221 69L211 77" fill="none" stroke="#527c99" stroke-width="2.1"/>
  <text x="185" y="50" class="emath">X</text>
  <text x="74" y="161">Base Gaussian</text>
  <text x="306" y="161">Flexible density</text>
</svg>

We could use a conditional normalising flow or flow matching.

</div>
<div>

**Predict a Gaussian**

<svg viewBox="0 0 390 170" class="enc-diagram posterior-plot" role="img" aria-label="Conceptual example. A neural network predicts the centre and covariance of a Gaussian.">
  <g v-for="x in [46,89]" :key="x">
    <path v-for="i in [1,2,3]" :key="i" :d="'M'+x+' '+(i*28+13)+' L'+(x+43)+' 41 M'+x+' '+(i*28+13)+' L'+(x+43)+' 69 M'+x+' '+(i*28+13)+' L'+(x+43)+' 97'" class="enc-wire"/>
  </g>
  <g v-for="x in [46,89,132]" :key="x">
    <circle v-for="i in [1,2,3]" :key="i" :cx="x" :cy="i*28+13" r="7.5" fill="#527c99" stroke="white" stroke-width="1.5"/>
  </g>
  <path d="M158 69H213L203 61M213 69L203 77" fill="none" stroke="#527c99" stroke-width="2.1"/>
  <text x="185" y="50" class="emath">μ, C</text>
  <g transform="translate(302 69) rotate(-32)">
    <ellipse v-for="r in [73,54,35,16]" :key="r" :rx="r" :ry="r*.52" stroke="#007776" stroke-width="1.9" fill="#007776" fill-opacity=".08"/>
    <circle r="3.5" fill="#006e70"/>
  </g>
  <text x="89" y="161">Neural network</text>
  <text x="302" y="161">Gaussian density</text>
</svg>

The network predicts the mean $\boldsymbol\mu$ and covariance $C$ directly.

</div>
</div>

<div class="family-choice" v-click="1">

The exact posterior given the full light curve is Gaussian. We use **Gaussianity** as our first inductive bias.

</div>

<script setup>
// An illustrative invertible shear of a standard Gaussian contour.
function transport(r) {
  const points = Array.from({ length: 120 }, (_, i) => {
    const a = i * Math.PI / 60
    const x = r * Math.cos(a)
    return [306 + 1.33*x, 91 + 0.71*r*Math.sin(a) - 0.020*x*x]
  })
  return 'M' + points.join('L') + 'Z'
}
</script>

<style>
.enc-family .families { display:grid; grid-template-columns:1fr 1fr; margin:24px 0 18px; text-align:center; }
.enc-family .families > div:first-child { padding-right:21px; }
.enc-family .families > div + div { padding-left:21px; border-left:1px solid var(--rule); }
.enc-family .families svg { margin:9px 0 16px; }
.enc-family .families .emath { font-family:KaTeX_Math,serif; }
.slidev-layout.enc-family p { margin:0; text-wrap:balance; }
.enc-family .families strong { font-size:22px; }
.enc-family .family-choice { border-top:1px solid var(--rule); padding-top:17px; font-size:22px; }
</style>

<!--
**Notes**

- Both sketches are conceptual. For each input X, a conditional normalising flow can transform a simple base density using an invertible map. Conditional flow matching learns a velocity field that transports samples. Either approach could model a more complicated posterior.
- We did not evaluate either approach. We might need fewer training examples if the estimator already knows the right family. This is a hypothesis about sample efficiency.
- [click] With all observations available, the periodic simulator gives an exact bivariate Gaussian. If a summary discards information, several light curves can share it. The conditional posterior given that summary may then be a non-Gaussian mixture. We test how far a Gaussian approximation takes us.
- A Gaussian in two dimensions needs surprisingly few numbers.

**Sources**

- lightcurve_npe/simulators/periodic.py, PeriodicSimulator.reference_posterior. lightcurve_npe/posterior/gaussian.py, GaussianNPE.forward.
- Both drawings illustrate model families. The curved contours show a quadratic shear of circular contours.
-->

---
layout: default
class: astromer-ii enc-gaussian-mlp
clicks: 3
---

<div class="mlp-content" @click="next()">

# Gaussian MLP

<div class="mlp-views" role="group" aria-label="MLP view" @click.stop @pointerdown.stop @mousedown.prevent>
  <button v-for="(tab, index) in views" :key="tab" type="button"
    :aria-pressed="view === tab" @click="step = index" @keydown.enter.stop @keydown.space.stop>{{ tab }}</button>
</div>

<div v-if="view === 'Architecture'">

A shared MLP predicts the **posterior mean and covariance**.

<div class="mlp-map">
<div class="mlp-inputs">
<div>

**M0 summary**

$\mathbf z\in\mathbb R^{256}$

</div>
<div>

**Auxiliary inputs**

$\boldsymbol{\sigma},\ \mathbf t$

</div>
</div>
<svg viewBox="0 0 304 220" class="enc-diagram" role="img" aria-label="Two inputs feed a shared multilayer perceptron. Two blue outputs give the mean. Three teal outputs specify a triangular covariance factor.">
  <path class="enc-wire" d="M1 56H25V165H1 M25 110H50 M42 103L50 110L42 117"/>
  <g stroke="#aac0ce" stroke-width="1.1">
    <g v-for="i in 6" :key="i">
      <line v-for="j in 6" :key="j" x1="70" :y1="25+27*i" x2="143" :y2="25+27*j"/>
      <line v-for="(y,j) in outputs" :key="'o'+j" x1="143" :y1="25+27*i" x2="223" :y2="y"/>
    </g>
  </g>
  <g v-for="x in [70,143]" :key="x">
    <circle v-for="i in 6" :key="i" :cx="x" :cy="25+27*i" r="8.5" fill="#527c99" stroke="white" stroke-width="1.5"/>
  </g>
  <circle v-for="(y,i) in outputs" :key="y" cx="223" :cy="y" r="9" :fill="i < 2 ? '#176baa' : '#007776'" stroke="white" stroke-width="1.5"/>
  <g fill="none" stroke-width="1.7">
    <path stroke="#176baa" d="M240 35H249V81H240 M249 58H295L287 51M295 58L287 65"/>
    <path stroke="#007776" d="M240 124H249V206H240 M249 165H295L287 158M295 165L287 172"/>
  </g>
  <text x="106" y="22" font-weight="600">Shared MLP</text>
  <text x="223" y="22" font-weight="600">5 outputs</text>
</svg>
<div class="mlp-outputs">
<div>

**Mean · 2 numbers**

$\widehat{\boldsymbol\mu}=(\widehat\mu_a,\widehat\mu_c)^\top$

</div>
<div>

**Covariance factor · 3 numbers**

$\displaystyle L=\begin{pmatrix}\ell_{11}&0\\\ell_{21}&\ell_{22}\end{pmatrix}$

</div>
</div>
</div>

<div class="mlp-posterior">

$$
q_\phi(\theta\mid\mathbf z,\boldsymbol{\sigma},\mathbf t)=\mathcal N\!\left(\widehat{\boldsymbol\mu},\,LL^\top\right)
$$

Each observation has a measurement uncertainty $\sigma_i$ and an observation time $t_i$.

</div>
</div>
<div v-else>
  <div class="contour-controls">
    <div class="contour-encoder">
      <strong>{{ view }}</strong>
      {{ encoders[view] }}
    </div>
    <div class="contour-options" role="group" aria-label="MLP inputs" @click.stop @pointerdown.stop @mousedown.prevent>
      <button v-for="option in inputs" :key="option.id" type="button"
        :aria-pressed="selected.id === option.id" :aria-label="option.name"
        @click="selected = option" @keydown.enter.stop @keydown.space.stop>
        <span v-if="option.color" :style="{ background: option.color }"></span>
        {{ option.label }}
      </button>
    </div>
  </div>
  <img class="contour-figure" :src="figures['./part4-plots/raw-inputs/' + view + '_raw_input_' + selected.id + '.png']"
    :alt="view + ', ' + selected.name + '. Filled Gaussian MLP regions and black exact 68% and 95% posterior contours for clean, median-noise and noisy stars. Red stars show the generating coefficients.'" />
</div>
</div>

<script setup>
import { computed, ref } from 'vue'
import { useNav, useSlideContext } from '@slidev/client'
const { next } = useNav()
const { $clicks: step } = useSlideContext()
const views = ['Architecture', 'M0', 'M1', 'M2']
const encoders = { M0: 'Baseline encoder', M1: 'Uncertainty embedding', M2: 'Bayesian value gating' }
const view = computed(() => views[step.value])
const outputs = [44, 72, 136, 165, 194]
const figures = import.meta.glob('./part4-plots/raw-inputs/M*_raw_input_*.png', { eager: true, query: '?url', import: 'default' })
const inputs = [
  { id: 'z', label: 'z', name: 'Encoder summary', color: '#4889df' },
  { id: 'z_sigma', label: 'z, σ', name: 'Summary and error bars', color: '#e87835' },
  { id: 'z_t_sigma', label: 'z, t, σ', name: 'Summary, times and error bars', color: '#1faa8a' },
  { id: 't_y_sigma', label: 't, y, σ', name: 'Times, magnitudes and error bars', color: '#8061dc' },
]
const selected = ref(inputs[0])
</script>

<style>
.slidev-layout.enc-gaussian-mlp { position:relative; }
.enc-gaussian-mlp .mlp-content { height:100%; }
.enc-gaussian-mlp .mlp-views { position:absolute; top:18px; right:42px; display:flex; gap:8px; }
.enc-gaussian-mlp button { display:flex; align-items:center; gap:7px; padding:6px 11px; font-size:18px; color:var(--quiet); border-bottom:3px solid transparent; }
.enc-gaussian-mlp button:hover { color:var(--teal); }
.enc-gaussian-mlp button[aria-pressed="true"] { color:var(--teal); font-weight:600; border-color:var(--teal); }
.enc-gaussian-mlp .mlp-views button { min-width:56px; justify-content:center; }
.enc-gaussian-mlp .contour-controls { display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--rule); }
.enc-gaussian-mlp .contour-encoder strong { margin-right:7px; }
.enc-gaussian-mlp .contour-options { display:flex; align-items:center; gap:4px; }
.enc-gaussian-mlp .contour-options button span { width:10px; height:10px; border-radius:50%; }
.enc-gaussian-mlp .contour-figure { width:calc(100% + 72px); max-width:none; height:auto; margin:14px -36px 0; }
.enc-gaussian-mlp .mlp-map { display:grid; grid-template-columns:205px 304px 1fr; align-items:center; margin:20px 0; text-align:center; }
.enc-gaussian-mlp .mlp-inputs, .enc-gaussian-mlp .mlp-outputs { display:grid; grid-template-rows:110px 110px; align-items:center; }
.enc-gaussian-mlp .mlp-inputs { padding-right:12px; }
.enc-gaussian-mlp .mlp-outputs { padding-left:8px; }
.slidev-layout.enc-gaussian-mlp .mlp-map p { margin:5px 0; }
.enc-gaussian-mlp .mlp-outputs strong { font-size:19px; }
.enc-gaussian-mlp .mlp-outputs > div:first-child strong { color:#176baa; }
.enc-gaussian-mlp .mlp-posterior { border-top:1px solid var(--rule); }
.enc-gaussian-mlp .mlp-posterior :deep(.katex-display) { font-size:24px; margin:15px 0 12px; }
.slidev-layout.enc-gaussian-mlp .mlp-posterior p { text-align:center; font-size:18px; margin:0; }
</style>

<!--
**Notes**

- Felicitas trained one multilayer perceptron to predict all five numbers of a bivariate Gaussian. The learned layer weights combine seven standardised summaries from frozen M0 into a 256-dimensional vector. In this example, the MLP also receives the measurement uncertainties and observation times for the full light curve.
- The diagram is schematic. Her network has two 256-unit hidden layers with SiLU activations. Two outputs locate the centre. The other three form the lower triangular factor L with a positive diagonal. After converting back to coefficient units, LLᵀ gives the covariance.
- How do the predicted contours change when we give the MLP different inputs?
- [click] M0 is the baseline encoder. Felicitas's raw-input plots show the original coefficients a and c for clean, median-noise and noisy examples. The red star marks the generating pair. Solid and dashed black curves enclose 68% and 95% of the exact posterior.
- The four input choices are the pooled summary, summary with uncertainties, summary with times and uncertainties, and raw times, magnitudes and uncertainties.
- [click] M1 injects reported uncertainties into its input embeddings.
- [click] M2 uses Bayesian value gating. The plot for the same input option gives an example of the different encoder.
- Notebook 11 compares separate Gaussian NPEs using M0, M1 and M2 on 4,744 held-out periodic curves. The Structured and radius-bounded runs in the following slides use frozen M0.

**Sources**

- Felicitas’s branch, origin/felicitas-main at e015ae7, my-notebooks/08_gamma_training.ipynb, GaussianNPE configuration. lightcurve_npe/posterior/npe.py, GaussianNPE.forward.
- Felicitas’s branch, origin/felicitas-main at 7b41f81 for M0 and M1 and 3e5dfc1 for M2. The twelve PDFs in contour_plots_raw were rendered as PNGs for Slidev.
- my-notebooks/11_posterior_evaluation.ipynb, held-out Gaussian NPE comparison.
-->

---
layout: default
class: astromer-ii enc-structured
clicks: 2
---

# Should covariance depend on magnitude?

<div class="dependencies">

$\boldsymbol\mu^\star(\mathbf t,{\color{#c41e32}\mathbf y},\boldsymbol\sigma)=C^\star F^\top{\color{#c41e32}\Sigma}^{-1}{\color{#c41e32}\mathbf y}$

$C^\star(\mathbf t,\boldsymbol\sigma)=(I+F^\top{\color{#c41e32}\Sigma}^{-1}F)^{-1}$

</div>

**STRUCTURED** gives only the mean branch access to the magnitudes.

<div class="structured" v-click="1">
<svg class="enc-diagram" viewBox="0 0 816 258" aria-hidden="true">
  <path class="enc-wire" d="M191 38V63 M625 38V63 M191 110V133 M625 110V133 M483 110V121H324V133 M191 175V230H283 M625 187V230H533"/>
  <path fill="#849aa9" d="M191 64l-5 -8h10z M625 64l-5 -8h10z M191 134l-5 -8h10z M625 134l-5 -8h10z M324 134l-5 -8h10z M284 230l-8 -5v10z M532 230l8 -5v10z"/>
  <rect class="enc-blue" x="1" y="64" width="380" height="46" rx="5"/>
  <rect class="enc-teal" x="435" y="64" width="380" height="46" rx="5"/>
  <text x="191" y="94" font-size="19px">Fuse each observation and pool</text>
  <text x="625" y="94" font-size="19px">Encode and pool noise features</text>
</svg>
<div class="branch-inputs">

Raw measurements $(t_i,{\color{#c41e32} y_i},\sigma_i)$

$(t_i,\sigma_i)$ only

</div>
<div class="branch-outputs">

Frozen M0 + pooled features $\to\widehat{\boldsymbol\mu}$

$\displaystyle\widehat C^{-1}=I+\frac{LL^\top}{s_{\rm rms}^{2}}$

</div>
<div class="merge">

$q_\phi=\mathcal N(\widehat{\boldsymbol\mu},\widehat C)$

</div>
</div>

<div v-if="$clicks < 2" class="rms" v-click="1">

$L$ is a learned triangular factor. The error bars set $s_{\rm rms}^2=\frac{1}{n}\sum_i\sigma_i^2$.

</div>
<div v-else class="structured-result">

STRUCTURED estimated the **mean better** than M0 but the **covariance much worse**.

</div>

<style>
.slidev-layout.enc-structured p { margin:0; }
.enc-structured .dependencies, .enc-structured .branch-inputs, .enc-structured .branch-outputs {
  display:grid; grid-template-columns:1fr 1fr; column-gap:52px; align-items:center; text-align:center;
}
.enc-structured .dependencies { font-size:21px; padding:8px 0 19px; margin-bottom:16px; border-bottom:1px solid var(--rule); }
.enc-structured .structured { position:relative; height:258px; margin:14px 0 8px; }
.enc-structured .structured > div { position:absolute; width:100%; }
.enc-structured .branch-inputs { top:4px; }
.enc-structured .branch-outputs { top:134px; height:46px; }
.enc-structured .merge { top:211px; text-align:center; font-size:24px; color:var(--teal); }
.enc-structured .rms { text-align:center; font-size:18px; color:var(--quiet); }
.enc-structured .structured-result { text-align:center; }
.enc-structured .structured-result strong:last-of-type { color:var(--rust); }
</style>

<!--
**Notes**

- We know that a posterior should respond to the statistical precision of the observations. Can we explicitly incorporate this property into the architecture?
- Look at the two exact expressions. Changing the measured magnitudes at fixed times and uncertainties can move the centre. It cannot change the full-data covariance in this simulator. We impose that conditional dependence structure as our second inductive bias.
- [click] On the left a shared encoder processes each raw triple (time divided by 100, magnitude, log uncertainty). Its pooled output joins the frozen M0 features aggregated over depth, the standardised curve means and the pooled noise features indicated by the arrow from the right. A separate head predicts the two coordinates of the mean.
- On the right a second encoder only sees time and log uncertainty. It predicts a lower triangular L with positive diagonal from pooled features. Dividing L by the root mean square reported error before forming the precision update keeps the prior precision I and guarantees a positive-definite result.
- Unlike the conventional Gaussian head, this model receives all raw observations. A change in accuracy can reflect both the new inputs and the architecture. It cannot establish that frozen M0 features are sufficient.
- [click] Across the same 4,744 stars, mean RMSE fell from 0.0980 for M0 to 0.0786 for STRUCTURED. The covariance term in forward KL rose from 2.006 to 2.302 nats, and the median radius ratio rose from 3.65 to 4.42.

**Sources**

- lightcurve_npe/simulators/periodic.py, reference_posterior. lightcurve_npe/posterior/structured.py, StructuredGaussianNPE.mean_and_noise and forward.
- 12_structured_npe.ipynb, RMS-scaled configuration with scale_precision_by_noise enabled. See part4-plots/structured-comparison.ipynb and results/periodic_v1/M0/evidence_radius_bounded/full/metrics.json for the M0 and STRUCTURED comparison.
-->

---
layout: default
class: astromer-ii enc-bound-geometry
---

# Posterior radius bounds

<div class="radius-advanced">VERY ADVANCED</div>

<div class="radius-guarantee">

$$
\widehat C^{-1}=I+WA_\phi,\qquad C_\star^{-1}=I+WQ,\qquad W=\sum_i\sigma_i^{-2}.
$$

<div class="radius-architecture" role="img" aria-label="Learn A phi from observation times and error bars with eigenvalues between 0.05 and 0.95.">
  <span>Observation times<br>and error bars</span>
  <span class="radius-arrow" aria-hidden="true">→</span>
  <span><strong>Learn <i>A</i><sub>ϕ</sub></strong><br>Bound its eigenvalues to [0.05, 0.95]</span>
</div>

**$Q$ enters only the proof.** The eigenvalue bounds are $[a_-,a_+]$ for $A_\phi$ and $[q_-,q_+]$ for $Q$.

$$
\boxed{\sqrt{\frac{1+Wq_-}{1+Wa_+}}
\;\le\;\frac{\text{learned radius}}{\text{exact radius}}
\;\le\;\sqrt{\frac{1+Wq_+}{1+Wa_-}}}.
$$

**Both radii shrink at the same rate at low noise** when $q_->0$.

</div>

<style>
.enc-bound-geometry .radius-advanced {
  position:absolute; top:36px; right:56px; padding:3px 9px;
  border:1px solid var(--rust); border-radius:4px; color:var(--rust);
  font-size:12px; font-weight:700; letter-spacing:.06em;
}
.enc-bound-geometry .radius-guarantee { max-width:790px; font-size:21px; line-height:1.4; }
.enc-bound-geometry .radius-guarantee :deep(.katex-display) { font-size:21px; margin:14px 0; }
.enc-bound-geometry .radius-architecture {
  display:grid; grid-template-columns:1fr 32px 1.7fr; max-width:550px;
  align-items:stretch; margin:13px 0 15px; font-size:15px; line-height:1.25;
}
.enc-bound-geometry .radius-architecture > span {
  display:block; padding:8px 7px; align-content:center; text-align:center;
  border:1px solid #85b7b4; border-radius:5px; background:#eaf5f3; color:#145554;
}
.enc-bound-geometry .radius-architecture > .radius-arrow {
  border:0; background:none; padding:0; color:#849aa9; font-size:20px;
}
</style>

<!--
**Notes**

- I used the reported error bars to compute W. The neural network with parameters ϕ learns Aϕ from the times and uncertainties with eigenvalues between 0.05 and 0.95. The exact design Q is used to derive and check the guarantee. Its smallest eigenvalue is (1 − |Σᵢ αᵢ exp(2iωtᵢ)|)/2, where αᵢ is the share of total precision contributed by observation i.
- For the same credibility level, the fourth-root determinant ratio is the radius ratio. Each precision determinant has two factors between one plus W times the smallest and largest eigenvalue. Taking their ratio and fourth root yields the expressions on the slide.
- If all uncertainties scale by s at fixed times and relative weights, W scales as s⁻². At low noise the two-sided bounds tend to √(q₋/a₊) and √(q₊/a₋). At high noise both radii tend to the prior radius.
- If the weighted design is exactly rank one, only one exact precision eigenvalue grows with W. The exact radius scales as W⁻¹⁄⁴, or s¹⁄². The learned eigenvalue floor still drives both directions to narrow, giving a radius that scales as s.

**Sources**

- lightcurve_npe/simulators/periodic.py, reference_posterior.
- lightcurve_npe/posterior/evidence.py, RadiusBoundedEvidenceGaussianNPE.
-->

---
layout: default
class: astromer-ii enc-pilot-ellipses
clicks: 1
---

<div class="pilot-content" @click="next()">

# 90% credible ellipses

<div class="pilot-encoder"><strong>Frozen {{ encoder }}</strong> · pooled layer summaries for Gaussian and Structured · final-layer tokens for Radius-bounded Evidence</div>

<div class="pilot-views"
  @click.stop @pointerdown.stop @mousedown.prevent>
  <div class="pilot-encoder-tabs" role="group" aria-label="Frozen encoder">
    <button v-for="variant in ['M0', 'M1', 'M2']" :key="variant" type="button"
      :aria-pressed="encoder === variant" @click="encoder = variant" @keydown.enter.stop @keydown.space.stop>{{ variant }}</button>
  </div>
  <div role="group" aria-label="Choose curves ranked by M0 Structured forward KL">
    <button v-for="(label, index) in ['Best', 'Worst']" :key="label" type="button"
      :aria-pressed="step === index" @click="step = index" @keydown.enter.stop @keydown.space.stop>{{ label }}</button>
  </div>
</div>
<img v-if="encoder !== 'M0'" class="pilot-grid" :src="variantPlot"
  :alt="`Six ${step === 0 ? 'lowest' : 'highest'} M0 Structured forward KL cases comparing the exact posterior and Gaussian, Structured, and Radius-bounded Evidence fits with ${encoder}.`"/>
<img v-else-if="step === 0" class="pilot-grid" src="./part4-plots/notebook13/best6-talk.svg"
  alt="Six of the ten lowest STRUCTURED forward KL values. Curves 260, 276 and 266 above 296, 258 and 298. Each panel compares Analytical, RADIUS, M0 and STRUCTURED posteriors."/>
<img v-else class="pilot-grid" src="./part4-plots/notebook13/worst6-talk.svg"
  alt="Six of the ten highest STRUCTURED forward KL values. Curves 295, 268 and 308 above 292, 256 and 271. Each panel compares Analytical, RADIUS, M0 and STRUCTURED posteriors."/>
</div>

<script setup>
import { computed, ref } from 'vue'
import { useNav, useSlideContext } from '@slidev/client'
const { next } = useNav()
const { $clicks: step } = useSlideContext()
const encoder = ref('M0')
const plots = import.meta.glob('./part4-plots/encoder-variants/*_credible_*.png', { eager: true, query: '?url', import: 'default' })
const variantPlot = computed(() => plots[`./part4-plots/encoder-variants/${encoder.value}_credible_${step.value === 0 ? 'best' : 'worst'}.png`])
</script>

<style>
.slidev-layout.enc-pilot-ellipses { position:relative; }
.enc-pilot-ellipses .pilot-encoder { margin:4px 0 5px; color:var(--quiet); font-size:15px; }
.enc-pilot-ellipses .pilot-views { position:absolute; right:42px; top:18px; display:flex; align-items:center; gap:8px; color:var(--quiet); }
.enc-pilot-ellipses .pilot-views > div { display:flex; }
.enc-pilot-ellipses .pilot-encoder-tabs { border-right:1px solid var(--rule); padding-right:8px; }
.enc-pilot-ellipses button { font-size:18px; padding:6px 10px; border-bottom:3px solid transparent; }
.enc-pilot-ellipses button:hover { color:var(--teal); }
.enc-pilot-ellipses button[aria-pressed="true"] { font-weight:600; color:var(--teal); border-color:var(--teal); }
.enc-pilot-ellipses .pilot-grid { width:calc(100% + 64px); max-width:none; max-height:410px; object-fit:contain; margin:-5px -32px 0; }
</style>

<!--
**Notes**

- These examples come from the 64-curve pilot in Notebook 13. Its radius-bounded model is the two-epoch fit. The full training run was evaluated separately on 4,744 curves.
- Each fit uses the selected frozen encoder. Gaussian and Structured take time-pooled summaries from the initial embedding and six transformer blocks. Structured also uses raw observations. Radius-bounded Evidence takes unpooled final-layer tokens for its mean and uses times and uncertainties for its covariance.
- The first three columns of the notebook’s Best 10 grid show ranks 1–3 above ranks 6–8 by STRUCTURED forward KL. Curve 276 illustrates how two methods can put the centre in different places even when both regions overlap the analytical posterior.
- [click] The same columns of the Worst 10 grid count from the highest Structured forward KL. All encoders use the original M0 Structured ranking and the same curve IDs in the same positions.

**Sources**

- my-notebooks/13_evidence_npe.ipynb and results/periodic_v1/M0/evidence_radius_bounded/smoke/posteriors.npz. part4-plots/notebook13/best10.py exports the two selections.
- experiments/evidence_npe/matched_encoder_plots.py generates the M1 and M2 views from the restored Gaussian, Structured and radius-bounded checkpoints.
-->

---
layout: default
class: astromer-ii enc-hybrid-design
---

# Mean error at high precision

<div class="mean-covariance">

The radius matches the analytical scale. The estimated centre is still shifted by $\delta=\widehat{\boldsymbol\mu}-\boldsymbol\mu^\star$.

$$
\underbrace{\tfrac12\delta^\top\widehat C^{-1}\delta}_{\text{Mean error in forward KL}}
$$

**The tighter the ellipse in the direction of the shift, the more that shift costs.**

</div>

<style>
.enc-hybrid-design .mean-covariance { max-width:790px; margin-top:44px; font-size:23px; line-height:1.45; }
.enc-hybrid-design .mean-covariance :deep(.katex-display) { margin:28px 0; font-size:28px; }
</style>

<!--
**Notes**

- The two-epoch radius-bounded covariance in the pilot has a median equivalent-radius ratio of about 1.006. Forward KL measures the displaced centre in units of the estimated covariance, so even a small shift in coefficient units can be large on a tight ellipse.
- The next slide shows the pilot Hybrid, which pairs the Structured mean with the radius-bounded covariance from the two-epoch checkpoint.

**Sources**

- 14_precision_factorized_npe.ipynb, Structured mean with the bounded covariance from notebook 13.
-->

---
layout: default
class: astromer-ii enc-hybrid-ellipses
clicks: 1
---

# Hybrid credible ellipses

<div class="hybrid-encoder"><strong>Frozen {{ encoder }}</strong> · Hybrid takes the Structured mean and the covariance from times and error bars</div>

<div class="hybrid-ellipse-controls"
  @click.stop @keydown.enter.stop @keydown.space.stop>
  <div class="hybrid-encoder-tabs" role="group" aria-label="Frozen encoder">
    <button v-for="variant in ['M0', 'M1', 'M2']" :key="variant" type="button"
      :aria-pressed="encoder === variant" @click="encoder = variant">{{ variant }}</button>
  </div>
  <div role="group" aria-label="Choose cases ranked by M0 Structured forward KL">
    <button type="button" :aria-pressed="step === 0" @click="step = 0">Best</button>
    <button type="button" :aria-pressed="step === 1" @click="step = 1">Worst</button>
  </div>
</div>

<div class="hybrid-ellipse-figure">
  <img v-if="encoder !== 'M0'" :src="variantPlot"
    :alt="`Six ${step === 0 ? 'low' : 'high'} M0 Structured forward-KL cases comparing the exact posterior with Structured, Radius-bounded Evidence, and Hybrid credible ellipses for ${encoder}.`" />
  <img v-else-if="step === 0" src="./part4-plots/notebook14/best_forward_kl.png"
    alt="Six low Structured forward-KL cases comparing exact, Structured, radius-bounded, and Hybrid 90% credible ellipses." />
  <img v-else src="./part4-plots/notebook14/worst_forward_kl.png"
    alt="Six high Structured forward-KL cases comparing exact, Structured, radius-bounded, and Hybrid 90% credible ellipses." />
</div>

<script setup>
import { computed, ref } from 'vue'
import { useSlideContext } from '@slidev/client'

const { $clicks: step } = useSlideContext()
const encoder = ref('M0')
const plots = import.meta.glob('./part4-plots/encoder-variants/*_hybrid_*.png', { eager: true, query: '?url', import: 'default' })
const variantPlot = computed(() => plots[`./part4-plots/encoder-variants/${encoder.value}_hybrid_${step.value === 0 ? 'best' : 'worst'}.png`])
</script>

<style>
.slidev-layout.enc-hybrid-ellipses { position:relative; }
.enc-hybrid-ellipses .hybrid-encoder { margin-top:4px; color:var(--quiet); font-size:15px; }
.enc-hybrid-ellipses .hybrid-ellipse-controls { position:absolute; top:30px; right:54px; z-index:1; display:flex; gap:8px; }
.enc-hybrid-ellipses .hybrid-ellipse-controls > div { display:flex; }
.enc-hybrid-ellipses .hybrid-encoder-tabs { border-right:1px solid var(--rule); padding-right:8px; }
.enc-hybrid-ellipses button { padding:6px 12px; border-bottom:3px solid transparent; font-size:18px; }
.enc-hybrid-ellipses button:hover { color:var(--teal); }
.enc-hybrid-ellipses button[aria-pressed="true"] { color:var(--teal); border-color:var(--teal); font-weight:600; }
.enc-hybrid-ellipses .hybrid-ellipse-figure { position:absolute; inset:100px 40px 16px; }
.enc-hybrid-ellipses .hybrid-ellipse-figure img { display:block; width:100%; height:100%; object-fit:contain; }
</style>

<!--
**Notes**

- The Hybrid uses the Structured mean, which takes pooled summaries from the selected frozen encoder and raw observations. It pairs that mean with the radius-bounded covariance computed from times and uncertainties.
- Both grids come from the 64-curve pilot. Each encoder uses the same cases and panel order from notebook 14’s original M0 Structured forward-KL ranking.
- [click] Switch to the high-KL cases.

**Source**

- my-notebooks/14_precision_factorized_npe.ipynb, Structured mean with the bounded covariance from notebook 13.
- experiments/evidence_npe/matched_encoder_plots.py generates the M1 and M2 views on the same curves.
-->

---
layout: default
class: astromer-ii enc-outlook
---

# Outlook and future research

<div class="outlook-content">

**Pretrain with uncertainty.** With more compute, pretrain the full ASTROMER encoder from scratch with the M1 and M2 uncertainty-aware designs.

**Test more realistic simulators.** Study how well we recover period and coherence time from stochastic stellar light curves.

<div class="outlook-simulator">

Two damped oscillators, a correlated background and measurement noise.

$$
\mathbf y\mid\mathbf t,\boldsymbol\sigma,P,\tau
\sim\mathcal N\!\left(m_0\mathbf 1,\ K_{P,\tau}+\operatorname{diag}(\sigma_i^2)\right),
\qquad \Delta_{ij}=|t_i-t_j|
$$

$$
[K_{P,\tau}]_{ij}
=\sum_{\ell=1}^{2}r_\ell^2 e^{-\Delta_{ij}/\tau_\ell}
\left[\cos\!\left(\frac{2\pi\Delta_{ij}}{P_\ell}\right)
+\frac{P_\ell}{2\pi\tau_\ell}\sin\!\left(\frac{2\pi\Delta_{ij}}{P_\ell}\right)\right]
+r_0^2e^{-\Delta_{ij}/\tau_0}.
$$

</div>
</div>

<style>
.enc-outlook .outlook-content { max-width:810px; margin-top:24px; font-size:21px; line-height:1.4; }
.enc-outlook .outlook-content p { margin:0 0 19px; }
.enc-outlook .outlook-simulator {
  padding:12px 18px 10px; border-left:3px solid #c9d0d4;
  background:#f5f6f7; color:#606c73; font-size:16px;
}
.enc-outlook .outlook-simulator p { margin:0; }
.enc-outlook .outlook-simulator :deep(.katex-display) { margin:10px 0; font-size:17px; }
</style>

<!--
**Notes**

- The current uncertainty-aware variants fine-tune from the original pretrained ASTROMER. A larger compute budget would allow uncertainty awareness throughout pretraining on astronomical light curves.
- In the stochastic simulator, the primary oscillator has period P and coherence time τ. The secondary oscillator uses 0.63P and 0.75τ. The background is an Ornstein–Uhlenbeck process with fixed coherence time τ₀. The r terms are the component RMS amplitudes.
- The observed light curve is Gaussian conditional on P and τ. The posterior over P and τ can have a more complicated shape.

**Source**

- lightcurve_npe/simulators/stochastic_lpv.py, StochasticLPVSimulator._covariance and _oscillator_covariance.
-->

---
layout: default
class: astromer-ii enc-stochastic-heatmaps
---

# Stochastic light-curve posteriors

<div class="stochastic-heatmaps">

M1-Σ lag-aware posterior probabilities with the exact 90% credible boundary.

<img src="./part4-plots/stochastic-posterior-heatmaps.svg"
  alt="Five stochastic posterior heatmaps with white exact 90% credible boundaries. From left to right, the cases show a close fit, a diffuse reference, two regions recovered, a second region missed, and an overestimated period. Red crosses mark the generating parameters." />

</div>

<style>
.enc-stochastic-heatmaps .stochastic-heatmaps p { margin:10px 0 18px; }
.enc-stochastic-heatmaps .stochastic-heatmaps img { display:block; width:100%; max-height:382px; object-fit:contain; }
</style>

<!--
**Notes**

- Colours show the saved M1-Σ lag-aware probabilities per grid point. The outline encloses the highest-probability cells whose exact probabilities add up to at least 90%. With a discrete grid, the actual enclosed mass can exceed 90%.
- Test rows 783 and 4392 show a close fit and a diffuse reference, with forward KL of 0.11 and 0.21 nats.
- In test row 1273 the learned posterior places 76% of its probability inside the two exact regions. Forward KL is 0.52 nats.
- In test row 2958 the learned posterior gives the second exact region only 3% probability. Forward KL is 1.29 nats.
- In test row 1728 the learned posterior peaks at a period of 99 days. The exact credible set spans 45–54 days in period. The learned posterior gives that set 3% probability, with forward KL of 3.71 nats.

**Sources**

- my-notebooks/15_stochastic_posterior.ipynb and experiments/stochastic_lpv/report.py, select_examples and _credible_boundary.
- results/stochastic_lpv_v1/npe/M1-STOCHASTIC-SIGMA/lag_aware/test_predictions.npz.
-->

---
layout: default
class: astromer-ii enc-flow-outlook
---

# Outlook on non-Gaussian posteriors

<div class="flow-outlook-content">

Flow matching on harmonic light curves can represent **curved credible regions**. In the noisy example, the exact posterior has several distinct modes.

<img src="./part4-plots/harmonic-flow-matching.png"
  alt="Felicitas’s harmonic flow-matching comparison for clean, median-noise, and noisy observations. Coloured regions compare P0 summary inputs, raw measurement inputs, and a periodogram baseline. Black contours show the exact 68% and 95% credible regions." />

</div>

<style>
.enc-flow-outlook .flow-outlook-content p { margin:9px 0 14px; }
.enc-flow-outlook .flow-outlook-content img { display:block; width:100%; max-height:375px; object-fit:contain; }
</style>

<!--
**Notes**

- Felicitas’s harmonic examples compare flow matching with P0 summaries, times and uncertainties against raw observations and a periodogram baseline.
- Black outlines mark the exact 68% and 95% credible regions. In the noisy example, the learned regions span several exact modes. Recovering their locations and relative weights is the next test.

**Source**

- Felicitas’s branch, origin/felicitas-main at 63a1610, contour_plots_harmonic/P0_flow_matching_posteriors_combined.pdf.
-->
