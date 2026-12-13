---
theme: default
title: Uncertainty-aware representations for Bayesian inference
colorSchema: light
transition: none
layout: default
class: a3 intro
fonts:
  sans: Inter
  local: [Inter]
---

# Does good reconstruction imply good inference?

We use the same encoder for two tasks. Each has its own measure of success.

| | Masked reconstruction | Bayesian inference |
|---|---|---|
| What do we predict? | A missing magnitude | A posterior for the signal coefficients |
| What do we measure? | Error in magnitude | Discrepancy from the exact posterior |

<v-click>

**Can a model predict a missing point accurately and still misjudge uncertainty?**

</v-click>

<style>
.slidev-layout.a3 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a3 h1 { font-weight: 650; font-size: 36px; line-height: 1.15; letter-spacing: -.035em; color: #123b58; margin: 0 0 18px; }
.a3 p { line-height: 1.4; opacity: 1; margin: 14px 0; }
.a3 strong { color: #006e70; font-weight: 600; }
.a3 table { width: 100%; border-collapse: collapse; font-size: 19px; line-height: 1.35; }
.a3 th, .a3 td { border-bottom: 1px solid #cad9e1; padding: 14px 12px 14px 0; text-align: left; }
.a3 th { color: #123b58; font-size: 18px; font-weight: 600; }
.a3.intro table { margin: 30px 0 34px; }
.a3.intro td { width: 36%; }
.a3.intro td:first-child { width: 28%; font-weight: 600; }
</style>

<!--
**Notes**

- In Part II the baseline gave a much wider credible region than the analytical posterior for one star. Could we fix this simply by training the reconstruction model for longer?
- The reconstruction loss measures errors at probed positions. The posterior network estimates a distribution over the coefficients a and c of the periodic signal.
- [click] Give the audience a moment to decide whether getting the missing magnitude right would settle the second question.


**Sources**

- Project notebooks 10_finetune_variants_ready.ipynb, section 2 on the reconstruction objective, and 11_posterior_evaluation.ipynb, fit_full and assess.
-->

---
layout: default
class: a3 same
---

# One prediction can fit two different posteriors

Suppose the signal at a missing observation equals the sine coefficient $a$.

<div class="intervals">
<svg viewBox="0 0 860 220" width="100%" role="img" aria-label="Two illustrative 90 percent credible intervals for a, both centred on 0.4. The narrow interval goes from 0.2 to 0.6. The wide one goes from minus 0.4 to 1.2.">
  <g v-for="tick in [-0.4,0,0.4,0.8,1.2]" :key="tick">
    <line :x1="516+360*(tick-0.4)" y1="28" :x2="516+360*(tick-0.4)" y2="153" stroke="#d7e2e9" />
    <text :x="516+360*(tick-0.4)" y="178" text-anchor="middle" style="font-size:17px !important" fill="#39576e">{{ tick.toFixed(1) }}</text>
  </g>
  <g v-for="row in [{y:58,d:0.2,name:'Narrow posterior',c:'#007776'},{y:124,d:0.8,name:'Wide posterior',c:'#b74817'}]" :key="row.name" :transform="'translate(0,'+row.y+')'">
    <text x="0" y="6" :fill="row.c" style="font-size:19px !important" font-weight="600">{{ row.name }}</text>
    <line :x1="516-360*row.d" :x2="516+360*row.d" y1="0" y2="0" :stroke="row.c" stroke-width="6"/>
    <line v-for="side in [-1,1]" :key="side" :x1="516+side*360*row.d" :x2="516+side*360*row.d" y1="-11" y2="11" :stroke="row.c" stroke-width="3"/>
    <circle cx="516" cy="0" r="9" :fill="row.c" stroke="white" stroke-width="2"/>
  </g>
  <text x="516" y="16" style="font-size:17px !important" font-weight="600" fill="#123b58" text-anchor="middle">Mean = 0.4</text>
  <text x="516" y="210" style="font-size:17px !important" text-anchor="middle" fill="#39576e">Sine coefficient a</text>
</svg>
</div>

Both give the same best prediction, **0.4**. The second 90% interval is four times as wide.

<v-click>

**An encoder can reconstruct optimally yet lose information needed for inference.**

</v-click>

<style>
.slidev-layout.a3 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a3 h1 { font-weight: 650; font-size: 36px; line-height: 1.15; letter-spacing: -.035em; color: #123b58; margin: 0 0 18px; }
.a3 p { line-height: 1.4; opacity: 1; margin: 14px 0; }
.a3 strong { color: #006e70; font-weight: 600; }
.a3.same .intervals { margin: 25px 0 24px; }
.a3.same p:last-of-type { margin-top: 22px; }
</style>

<!--
**Notes**

- This is a teaching example. Choose a phase where the sine equals one and the cosine equals zero. The noiseless magnitude is then a. Independent, zero-mean measurement noise leaves the conditional mean unchanged.
- The lines show two possible 90% credible intervals for a. Each dot marks a posterior mean. Ask the audience to supply one number for the missing magnitude.
- Under expected squared error the optimal point prediction is the conditional mean. Both predictions are 0.4. A summary retaining only that mean solves this prediction problem yet cannot distinguish the two posterior widths.
- [click] Sufficiency means keeping all the information relevant to the parameters. This example shows why reconstruction alone provides no guarantee. A particular encoder can still retain more information than its decoder needs.
- The argument concerns one squared-error prediction. Our training implementation aggregates errors across probed positions and takes a batch root mean square.


**Sources**

- Illustration using the signal in lightcurve_npe/simulators/periodic.py, PeriodicSimulator.signal. The example uses Gaussian posteriors with equal means and central 90% intervals [0.2, 0.6] and [−0.4, 1.2]. These are illustrative distributions.
-->

---
layout: default
class: a3 split-error
---

<div class="adv">Advanced - optional</div>

# Where does posterior error come from?

We infer coefficients $\theta=(a,c)$ from a summary $S$ of the full curve $X$.

$$
\underbrace{\mathbb E_X\,D_{\rm KL}\!\left(p(\theta\mid X)\,\Vert\,q_\phi(\theta\mid S)\right)}_{\text{posterior error averaged over simulations}}
$$

<v-click>

$$
=\quad
\underbrace{I(\theta;X\mid S)}_{\text{information lost in the summary}}
\quad+\quad
\underbrace{\mathbb E_S\,D_{\rm KL}\!\left(p(\theta\mid S)\,\Vert\,q_\phi(\theta\mid S)\right)}_{\text{estimation error given the summary}}
$$

</v-click>

<div class="key">

$p$ denotes the true conditional distribution. The network with parameters $\phi$ estimates it with $q_\phi$.

$D_{\rm KL}$ measures distributional discrepancy. $I$ denotes conditional mutual information.

</div>

<v-click>

**Bayesian sufficiency** means $I(\theta;X\mid S)=0$.

</v-click>

<style>
.slidev-layout.a3 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a3 h1 { font-weight: 650; font-size: 36px; line-height: 1.15; letter-spacing: -.035em; color: #123b58; margin: 0 0 18px; }
.a3 p { line-height: 1.4; opacity: 1; margin: 14px 0; }
.a3 strong { color: #006e70; font-weight: 600; }
.a3 .adv { float: right; color: #a4441a; font-size: 16px; font-weight: 600; margin-top: 10px; }
.a3 :deep(.katex) { font-size: 1.1em; }
.a3.split-error .katex-display { margin: 19px 0; font-size: 21px; }
.a3.split-error .key p { font-size: 17.5px; line-height: 1.36; margin: 8px 0; color: #34556b; }
.a3.split-error .key { margin: 25px 0 17px; }
</style>

<!--
**Notes**

- Optional. We average over the joint distribution defined by the prior and simulator, keeping the learned networks fixed. The summary S includes the pooled representation and both means used by the estimator.
- KL stands for Kullback–Leibler divergence. Here we take the exact posterior as the reference. A divergence of zero means the distributions agree almost everywhere.
- [click] To derive the identity, split the expected log ratio log[p(θ given X) / q(θ given S)] by inserting p(θ given S) in both the numerator and denominator. The first expected log ratio is conditional mutual information because S is a deterministic function of X. Conditioning the second on S gives the expected KL divergence on the right.
- The two terms are nonnegative. A measured total error alone does not tell us how much comes from either source.
- [click] The first term vanishes exactly when conditioning on the full observations gives the same posterior as conditioning on the summary, almost surely under the simulator.


**Sources**

- Chain rule for relative entropy applied to a deterministic summary. The derivation appears in the notes above. The summary inputs follow Notebook 11_posterior_evaluation.ipynb, rows.
-->

---
layout: default
class: a3 failure
---

# Two ways a posterior estimate can go wrong

<div class="pair">
<div>

### The encoder loses information

Two curves with different error bars can produce the same summary.

**Can the estimator tell them apart?**

</div>
<div>

### The estimator uses it poorly

The summary may retain the error bars, yet the network can still predict the wrong width.

**Did it learn the right distribution?**

</div>
</div>

<v-click>

Even a perfect estimator cannot recover information the encoder discarded.

**We will give ASTROMER access to the error bars in two different ways.**

</v-click>

<style>
.slidev-layout.a3 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a3 h1 { font-weight: 650; font-size: 36px; line-height: 1.15; letter-spacing: -.035em; color: #123b58; margin: 0 0 18px; }
.a3 p { line-height: 1.4; opacity: 1; margin: 14px 0; }
.a3 strong { color: #006e70; font-weight: 600; }
.a3.failure .pair { display: grid; grid-template-columns: 1fr 1fr; gap: 46px; margin: 50px 0 48px; }
.a3.failure h3 { color: #123b58; font-size: 22px; font-weight: 600; line-height: 1.25; padding-bottom: 11px; border-bottom: 1px solid #c7d7df; }
.a3.failure .pair p { line-height: 1.44; font-size: 19px; margin-top: 18px; }
.a3.failure .pair p:first-of-type { min-height: 86px; }
</style>

<!--
**Notes**

- If the audience skipped the optional slide, recall what happened to M0 when the error bars grew while times and magnitudes stayed fixed. The estimator received identical inputs.
- If we fix that problem, the posterior network may still have too little training data or too restrictive a distribution family.
- [click] This distinction motivates the next two experiments. Both target the information available to the encoder. We evaluate the combined system using a separately trained posterior estimator for each variant.
- A poor posterior by itself cannot establish that the encoder lost information.


**Sources**

- Project notebooks 06_representation_extraction.ipynb, sensitivity to reported uncertainties, and 11_posterior_evaluation.ipynb, estimator inputs and evaluation.
-->

---
layout: default
class: a3 embed
---

<div class="adv">Advanced - optional</div>

# M1 learns an uncertainty embedding

For observation $i$, the initial ASTROMER vector $\mathbf h_i^{(0)}$ combines magnitude and time.

$$
\mathbf h_i^{(0)}
=
\underbrace{W_m\widetilde y_i+\mathbf b_m}_{\text{magnitude embedding}}
+
\underbrace{\operatorname{PE}(\widetilde t_i)}_{\text{time encoding}}
$$

<v-click>

$$
\boxed{
\mathbf h_i^{(0)}
= W_m\widetilde y_i+\mathbf b_m
+\operatorname{PE}(\widetilde t_i)
+\underbrace{{\color{#007776}W_\sigma\log\!\left(\frac{\sigma_i}{\sigma_{\rm ref}}\right)}}_{\text{learned reliability embedding}}
}
$$

</v-click>

<div class="definitions">

| Symbol | Meaning |
|---|---|
| $\widetilde y_i,\ \widetilde t_i$ | Centred magnitude and time |
| $W_m,\ W_\sigma\in\mathbb R^{256\times1}$ | Learned magnitude and uncertainty projections |
| $\mathbf b_m\in\mathbb R^{256}$ | Learned magnitude bias |
| $\operatorname{PE}$ | Sinusoidal time encoding |
| $\sigma_i,\ \sigma_{\rm ref}$ | Reported standard deviation and reference scale of 1 magnitude |

</div>

<style>
.slidev-layout.a3 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a3 h1 { font-weight: 650; font-size: 36px; line-height: 1.15; letter-spacing: -.035em; color: #123b58; margin: 0 0 18px; }
.a3 p { line-height: 1.4; opacity: 1; margin: 14px 0; }
.a3 strong { color: #006e70; font-weight: 600; }
.a3 .adv { float: right; color: #a4441a; font-size: 16px; font-weight: 600; margin-top: 10px; }
.a3 :deep(.katex) { font-size: 1.1em; }
.a3 table { width: 100%; border-collapse: collapse; font-size: 19px; line-height: 1.35; }
.a3 th, .a3 td { border-bottom: 1px solid #cad9e1; padding: 14px 12px 14px 0; text-align: left; }
.a3 th { color: #123b58; font-size: 18px; font-weight: 600; }
.a3.embed p { font-size: 19px; margin: 10px 0; }
.a3.embed .katex-display { font-size: 20px; margin: 13px 0; }
.a3.embed .definitions table { font-size: 16.8px; line-height: 1.2; margin: 10px 0 0; }
.a3.embed .definitions td, .a3.embed .definitions th { padding: 4px 8px 4px 0; }
.a3.embed .definitions td:first-child { width: 30%; }
</style>

<!--
**Notes**

- Optional. The top equation writes the magnitude map and sinusoidal time encoding from Part II explicitly. We show extraction without artificial masking. During training M1 replaces an intentionally hidden input magnitude with the learned token.
- [click] The new matrix has 256 rows and one column. Each coordinate gets its own learned multiplier for the logarithm of the reported standard deviation relative to one magnitude.
- Use the positive raw standard deviation. Centring this channel would lose the absolute scale and could produce nonpositive inputs to the logarithm.
- At initialization the new projection is zero. Scaling all errors by a factor r later adds Wσ times log r to the embedding, with other inputs fixed. The architecture does not require a noisy measurement to have less influence.
- The two equations compare the architecture with and without the extra term. We train each encoder independently, so their fitted shared weights may differ.


**Sources**

- Project notebook 09_uncertainty_embedding(1).ipynb, sections on the uncertainty projection and parameter transfer.
- Notebook 10_finetune_variants_ready.ipynb, sections 3 and 4. ASTROMER 2 fork, src/layers/encoders.py, Encoder.input_format.
-->

---
layout: default
class: a3 embedding-example
---

# M1 can tell two error bars apart

Keep the time and measured magnitude fixed. Change only the reported error.

<div class="sample">Illustrative feature with an uncertainty weight of 0.10</div>

| Reported error | Starting value | Uncertainty adjustment | New value |
|---:|---:|---:|---:|
| 0.1 magnitude | 0.50 | −0.23 | **0.27** |
| 1.0 magnitude | 0.50 | 0.00 | **0.50** |

<v-click>

**M1 learns how to use the error bar.**

Each of the 256 features can respond differently to the same change in error.

</v-click>

<style>
.slidev-layout.a3 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a3 h1 { font-weight: 650; font-size: 36px; line-height: 1.15; letter-spacing: -.035em; color: #123b58; margin: 0 0 18px; }
.a3 p { line-height: 1.4; opacity: 1; margin: 14px 0; }
.a3 strong { color: #006e70; font-weight: 600; }
.a3 table { width: 100%; border-collapse: collapse; font-size: 19px; line-height: 1.35; }
.a3 th, .a3 td { border-bottom: 1px solid #cad9e1; padding: 14px 12px 14px 0; text-align: left; }
.a3 th { color: #123b58; font-size: 18px; font-weight: 600; }
.a3.embedding-example .sample { margin: 41px 0 7px; font-weight: 600; color: #123b58; }
.a3.embedding-example table { margin: 0 0 34px; }
.a3.embedding-example th, .a3.embedding-example td { text-align: right; padding: 13px 8px; }
.a3.embedding-example td:first-child, .a3.embedding-example th:first-child { text-align: left; }
.a3.embedding-example td:last-child { font-size: 23px; }
</style>

<!--
**Notes**

- Read across the first row. Suppose a feature begins at 0.50 and its learned uncertainty coefficient is 0.10. The adjustment for an error of 0.1 magnitude is 0.10 times the natural logarithm of 0.1, approximately −0.23.
- The second error equals the reference scale. Its logarithmic adjustment is zero. The numbers illustrate the mechanism and do not come from a fitted coordinate.
- [click] A different coordinate can have a negative learned weight. A larger coordinate does not mean greater trust. The following transformer blocks decide what to do with the changed vector.
- M1 adds 256 uncertainty parameters. M2 instead changes the information each observation contributes inside attention.


**Sources**

- Worked example of the M1 projection in Notebook 10_finetune_variants_ready.ipynb, section 4, with an illustrative starting value and weight.
-->

---
layout: default
class: a3 gating
---

<div class="adv">Advanced - optional</div>

# M2 uses Bayesian value gating

The signal $x$ has prior scale $\tau$. We observe $y$ with noise standard deviation $\sigma$.

$$
x\sim\mathcal N(0,\tau^2),\quad y\mid x\sim\mathcal N(x,\sigma^2)
\qquad
\mathbb E[x\mid y]=\underbrace{\frac{\tau^2}{\tau^2+\sigma^2}}_{\text{shrinkage factor}}\,y
$$

<v-click>

M2 borrows this factor and learns a separate scale $\tau$ for each attention head.

$$
\boxed{
\mathbf o_i=\sum_{j=1}^{200}
\underbrace{A_{ij}}_{\text{attention weight}}
\ \underbrace{{\color{#007776}\frac{\tau^2}{\tau^2+\sigma_j^2}}}_{\text{reliability gate}}
\ \underbrace{\mathbf v_j}_{\text{value vector}}
}
$$

Observation $j$ contributes to the head output $\mathbf o_i$ at point $i$. Its reported error is $\sigma_j$.

**The gate scales the value vector while preserving the attention weight.**

</v-click>

<style>
.slidev-layout.a3 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a3 h1 { font-weight: 650; font-size: 36px; line-height: 1.15; letter-spacing: -.035em; color: #123b58; margin: 0 0 18px; }
.a3 p { line-height: 1.4; opacity: 1; margin: 14px 0; }
.a3 strong { color: #006e70; font-weight: 600; }
.a3 .adv { float: right; color: #a4441a; font-size: 16px; font-weight: 600; margin-top: 10px; }
.a3 :deep(.katex) { font-size: 1.1em; }
.a3.gating .katex-display { margin: 24px 0; font-size: 21px; }
.a3.gating p { font-size: 19px; }
</style>

<!--
**Notes**

- Optional. For a zero-mean Gaussian prior and independent Gaussian noise, posterior precision equals prior precision plus measurement precision. The posterior mean therefore multiplies the observation by the shrinkage factor shown above.
- [click] The scalar result motivates a design choice. A learned 64-dimensional contextual value need not obey this scalar observation model. The gate is a hypothesis about how to use uncertainty.
- M2 multiplies each projected value by a scalar. It keeps the attention softmax calculation intact and does not renormalize the gated weights. Changes in earlier blocks can still alter later attention scores.
- The 200 positions are the complete observation window at inference. Each head in each block learns a separate positive scale through a log parameter. Four heads in six blocks give 24 uncertainty-specific parameters.


**Sources**

- Notebook 10_finetune_variants_ready.ipynb, section 5, value_gates, _gated_block and BayesianGatedEncoder. The scalar posterior follows from completing the square for the displayed Gaussian model.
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
<div class="controls" @click.stop @pointerdown.stop @keydown.stop @touchstart.stop>
  <label>Reported error <output>{{ sigma.toFixed(1) }}</output>
    <input v-model.number="sigma" type="range" min="0.1" max="4" step="0.1" aria-label="Reported error in magnitudes" />
  </label>
  <label>Head scale <output>{{ tau.toFixed(1) }}</output>
    <input v-model.number="tau" type="range" min="0.1" max="3" step="0.1" aria-label="Head scale in magnitudes" />
  </label>
  <div class="answer"><b>{{ (100*gate).toFixed(1) }}%</b> retained</div>
</div>
</div>

<div class="numerical">In our earlier example, a contribution of <b>−0.30</b> becomes <strong>{{ (-0.30*gate).toFixed(3).replace('-', '−') }}</strong>.</div>

<script setup>
import { ref, computed } from 'vue'
const sigma = ref(2)
const tau = ref(1)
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

- Recall the second row of the three-observation example. Its attention weight was 0.3 and its value coordinate was −1. The ungated contribution was −0.30.
- The orange dot starts at an error twice the head scale. The gate keeps 20%, so the contribution becomes −0.06. Both controls use magnitude units.
- Move the reported error to 1.0 while the head scale stays at 1.0. Half the value now passes through. Increasing the head scale at fixed error produces less attenuation.
- During inference the learned scale is fixed. The second slider lets us compare how two heads with different fitted scales would treat the same observation.
- The extra scale is specific to each of the 24 heads across the six blocks. The demonstration isolates one value contribution with all other quantities fixed.


**Sources**

- Notebook 10_finetune_variants_ready.ipynb, section 5. The live graph evaluates the implemented gate. The original scalar contribution is the illustrative example from Part II.
-->

---
layout: default
class: a3 evaluation
---

# Do the error bars improve inference?

Each encoder starts from the same pretrained ASTROMER 2 weights.

| Encoder | Where the reported errors enter | Extra uncertainty parameters |
|---|---|---:|
| M0 | No direct input | 0 |
| M1 | Initial embedding | 256 |
| M2 | Attention value vectors | 24 |

<v-click>

**Reconstruction**  How accurately do we recover the probed magnitudes?

**Inference**  How closely do the estimated posteriors match the exact ones?

</v-click>

<div class="caveat">M0 handled masking differently. This comparison alone cannot isolate the effect of error bars.</div>

<style>
.slidev-layout.a3 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a3 h1 { font-weight: 650; font-size: 36px; line-height: 1.15; letter-spacing: -.035em; color: #123b58; margin: 0 0 18px; }
.a3 p { line-height: 1.4; opacity: 1; margin: 14px 0; }
.a3 strong { color: #006e70; font-weight: 600; }
.a3 table { width: 100%; border-collapse: collapse; font-size: 19px; line-height: 1.35; }
.a3 th, .a3 td { border-bottom: 1px solid #cad9e1; padding: 14px 12px 14px 0; text-align: left; }
.a3 th { color: #123b58; font-size: 18px; font-weight: 600; }
.a3.evaluation table { margin: 24px 0 26px; }
.a3.evaluation td, .a3.evaluation th { padding: 10px 6px; }
.a3.evaluation th:last-child, .a3.evaluation td:last-child { text-align:right; }
.a3.evaluation td:first-child { font-weight:600; }
.a3.evaluation strong { display:inline-block; width: 176px; }
.a3.evaluation .caveat { margin-top:22px; font-size: 16.5px; line-height: 1.35; color:#475e71; }
</style>

<!--
**Notes**

- M1 and M2 each start from a fresh copy of the original pretrained encoder. M2 uses the ordinary input embedding. The extra counts refer only to parameters that handle uncertainty.
- [click] Evaluate reconstruction on the same validation masks and evaluate posterior recovery on matching simulation IDs. Fit a separate posterior network for each frozen encoder with the same training budget.
- For the posterior comparison, average the forward KL divergence from the analytical reference to the estimate. Inspect the credible regions and their empirical coverage as well.
- In our earlier M0 run, the input masking path differed from the explicit learned replacement used in M1 and M2. A matched baseline using that same replacement would be needed to isolate the change. M1 and M2 are hypotheses here. This slide makes no claim that either wins.
- The next question is whether the ordering by reconstruction error agrees with the ordering by posterior quality.


**Sources**

- Project notebooks 05_finetuning.ipynb, 09_uncertainty_embedding(1).ipynb, masking checks, and 10_finetune_variants_ready.ipynb, sections 3 through 5.
- Notebook 11_posterior_evaluation.ipynb, rows, fit_full and assess.
-->
