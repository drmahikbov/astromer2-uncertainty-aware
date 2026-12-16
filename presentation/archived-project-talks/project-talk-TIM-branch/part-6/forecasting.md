---
class: astromer-ii fc fc-intro
transition: none
---

<div class="fc-cover-title">
<div class="fc-part">Part V</div>

# Uncertainty-Aware <br>Time-Series Forecasting

</div>

<svg viewBox="0 0 980 551" class="fc-cover" role="img" aria-label="A dotted history branches into many possible sinusoidal continuations. An orange line traces their mean." :class="{'fc-live': active && !isPrintMode && ['slide','presenter'].includes($renderContext)}">
  <g v-once>
    <polyline :points="historyDots.map(p=>p.join(',')).join(' ')" fill="none" stroke="#007776" stroke-width="1.7" opacity=".38"/>
    <circle v-for="([x,y],i) in historyDots" :key="i" :cx="x" :cy="y" r="4.3" fill="#007776"/>
    <g class="fc-fan">
      <polyline v-for="(trace,r) in traces" :key="r" :points="trace" pathLength="1" :stroke="r%5 ? '#008581' : '#123b58'" :opacity=".14+.45*Math.exp(-((r-16)**2)/60)" fill="none" :stroke-width="r%5?1.3:1.7"/>
      <polyline :points="average" pathLength="1" stroke="#c65520" fill="none" stroke-width="4"/>
    </g>
    <circle cx="482" cy="386" r="12" stroke="#c65520" fill="white" stroke-width="1.6"/>
    <circle cx="482" cy="386" r="7" fill="#c65520"/>
  </g>
</svg>

<script setup>
import { useIsSlideActive, useNav } from '@slidev/client'
const active=useIsSlideActive()
const { isPrintMode }=useNav()
const historyDots=Array.from({length:41},(_,i)=>{
  const t=i-40
  return [482+10.2*t,386-84*Math.sin(Math.PI*t/10)-7*Math.sin(2.6*t)]
})
const wave=(t,r)=>386-84*Math.sin(t*(Math.PI/102+(r-16)*.00039))
const trace=fn=>Array.from({length:221},(_,j)=>[482+2*j,fn(2*j).toFixed(2)].join(',')).join(' ')
const traces=Array.from({length:33},(_,r)=>trace(t=>wave(t,r)))
const average=trace(t=>traces.reduce((s,_,r)=>s+wave(t,r),0)/traces.length)
</script>

<!--
**Notes**

- We have seen how different error bars can change an inference problem. Now give every measurement the same error bar. Which future should the encoder predict?
- The dotted signal and the fan of possible continuations illustrate the idea. The next slide uses a simulated window from the experiment.
-->

---
class: astromer-ii fc fc-expected
clicks: 1
---

# Beyond Heteroscedastic Measurement Uncertainty

<div class="fc-example">
<div v-if="$clicks===0" class="fc-lead">Should a transformer encoder be uncertainty-aware at <strong>constant noise variance</strong>?</div>
<div v-else class="fc-lead">Several frequencies fit the same history. Each predicts a different future.</div>

<svg class="fc-window" viewBox="0 0 816 165" role="img" :aria-label="$clicks===0?'Thirty noisy measurements of a sinusoid and the seven clean future targets.':'Three plausible sinusoids given the same measurements, with the posterior mean forecast.'">
  <rect x="660" y="32" width="155" height="130" fill="#fff5eb" rx="3"/>
  <path d="M10 85H805 M660 31V162" stroke="#a8bcc8" stroke-width="1.3" stroke-dasharray="4 4"/>
  <g v-if="$clicks===0">
    <path :d="line(trueFreq,0,29.5)" stroke="#007776" stroke-width="2.6" fill="none"/>
    <path :d="line(trueFreq,29.5,36)" stroke="#bb4b15" stroke-width="2.6" fill="none"/>
    <circle v-for="h in 7" :key="h" :cx="x(29+h)" :cy="y(sine(trueFreq,29+h))" r="4.4" fill="#bb4b15"/>
  </g>
  <g v-else class="fc-reveal">
    <path v-for="f in freqs" :key="f" :d="line(f,0,36)" fill="none" stroke="#008681" stroke-width="2.1" opacity=".72"/>
    <polyline :points="forecast.map((z,h)=>x(30+h)+','+y(z)).join(' ')" stroke="#bb4b15" stroke-width="3.5" fill="none"/>
    <circle v-for="(z,h) in forecast" :key="h" :cx="x(30+h)" :cy="y(z)" r="4.8" fill="#bb4b15" stroke="white" stroke-width="1.1"/>
  </g>
  <circle v-for="(z,i) in observed" :key="i" :cx="x(i)" :cy="y(z)" r="4.7" stroke="white" stroke-width="1.2" fill="#123b58"/>
  <circle cx="14" cy="14" r="4.7" fill="#123b58"/>
  <text x="28" y="20">n = 30 noisy readings</text>
  <path d="M252 14h34" stroke="#007776" stroke-width="3"/>
  <text x="296" y="20" fill="#006e70">{{$clicks===0?'Clean signal':'Plausible clean signals'}}</text>
  <text x="737" y="20" text-anchor="middle" fill="#a84413">{{$clicks===0?'7 clean targets':'Mean forecast'}}</text>
</svg>
<div v-if="$clicks===0" class="fc-setup">

$$
X_j=\sin(2\pi f t_j),\qquad f\sim\mathcal N(1.5,1^2)\ \text{truncated to }[0,3]
$$

$$
\mathbf X=(X_1,\ldots,X_n)^\top,\quad \mathbf Y=\mathbf X+\boldsymbol\varepsilon,\quad
\boldsymbol\varepsilon\sim\mathcal N(\mathbf 0,\sigma^2 I_n)
$$

For $h=1,\ldots,7$, predict $Z_h=X_{n+h}+\nu_h$. Here the target noise $\nu_h=0$.

$$
a_h^\star(\mathbf y)=\arg\min_a\ \underbrace{\mathbb E\!\left[(Z_h-a)^2\mid\mathbf Y=\mathbf y\right]}_{\text{conditional risk }R_h(a\mid\mathbf y)}
$$

</div>
<div v-else class="fc-derive fc-reveal">

$$
a_h^\star(\mathbf y)=\mathbb E[Z_h\mid\mathbf Y=\mathbf y]
$$

Suppose $F_{\theta,h}(\mathbf x)\approx\mathbb E[Z_h\mid\mathbf X=\mathbf x]$ for clean histories. Then

$$
a_h^\star(\mathbf y)\approx\mathbb E\!\left[F_{\theta,h}(\mathbf X)\mid\mathbf Y=\mathbf y\right]
$$

Averaging $K$ forecasts requires $K$ passes through the encoder and head.

</div>
</div>

<script setup>
import data from '/part-6/figures/sine.json'
const {observed, trueFreq, freqs, forecast}=data.example
const x=j=>11+22*j
const y=z=>85-28*z
const sine=(f,j)=>Math.sin(2*Math.PI*f*.1*j)
const line=(f,a,b)=>Array.from({length:Math.round((b-a)*10)+1},(_,r)=>{const j=a+r/10;return (r?'L':'M')+x(j)+' '+y(sine(f,j))}).join(' ')
</script>

<!--
**Notes**

- A reliability gate would give every reading the same factor. We can still use uncertainty about which clean trajectories explain the observations. Amplitude is one, phase is zero, and a single unknown frequency governs each window. The sampling interval is 0.1 s.
- We condition on a fixed noise level. The clean history X and noisy history Y each have n = 30 entries. The loss conditional on the readings is the conditional risk. Its minimum over forecasts is the conditional Bayes risk. The target can include future noise νₕ, independent of the signal and observation noise, with mean zero and variance τₕ². The experiment uses seven clean targets, so νₕ is zero. Adding such noise would leave the optimal point prediction unchanged.
- [click] The posterior puts weight on several frequencies. Each draw determines a whole history. The orange forecast integrates over the entire posterior at each lead. The three curves show selected posterior quantiles. The approximation assumes that the clean history contains the predictive information and that the forecaster approximates its conditional mean. See Appendix 7.


**Sources**

- Project proposal, pp. 1–3 and Appendix B. Equations use the target and fixed variance of the experiment.
- Tim Rudolph, Uncertainty Is All You Need, §§1 and 3. See docs/models-and-samplers.md for the residual connection.
- data/datasets/noisy_sine_forecasting/h7_std1_v20_n8192/sigma_007.npz, zero-based test window 6111, variance 14/19. Trapezoidal integration over 12,001 equally spaced frequencies. The curves use the 5th, 50th and 95th posterior frequency percentiles.
-->

---
class: astromer-ii fc fc-message
---

# Expected Attention over Plausible Histories

<div class="fc-expect">

**Uncertainty-aware attention (UAA)** combines messages from $K$ histories.

$$
\overline{\mathbf o}_i(\mathbf y)=\mathbb E[\mathbf o_i(\mathbf X)\mid\mathbf Y=\mathbf y]
\approx\sum_{k=1}^K w_k\,\mathbf o_i(\mathbf x_k)
$$

<svg class="fc-flow" viewBox="0 0 816 202" role="img" aria-label="Three candidate histories with distinct frequencies pass through the same first attention sublayer. Their weighted states merge before a single pass through the rest of the encoder and the head.">
  <g text-anchor="middle" font-weight="600">
    <text x="100" y="21">Clean histories</text>
    <text x="310" y="21">Shared weights</text>
    <text x="488" y="21">Weighted mean</text>
    <text x="700" y="21">One pass</text>
  </g>
  <g v-for="(f,k) in freqs" :key="k">
    <polyline :points="mini(f,60+52*k)" stroke="#007776" stroke-width="2.3" fill="none"/>
    <path :d="'M202 '+(60+52*k)+'h26'" class="fc-wire"/>
    <rect x="228" :y="41+52*k" width="164" height="38" rx="5" fill="#e7f5f2" stroke="#40968c"/>
    <text x="310" :y="66+52*k" text-anchor="middle" fill="#006e70" font-weight="600">First attention</text>
    <path :d="'M392 '+(60+52*k)+' C430 '+(60+52*k)+' 433 112 464 112'" fill="none" stroke="#007776" stroke-width="2.6"/>
    <text x="402" :y="[52,103,184][k]" class="fc-variable" fill="#006e70">w<tspan style="font:14px KaTeX_Main,serif;baseline-shift:-.23em">{{k+1}}</tspan></text>
  </g>
  <circle cx="488" cy="112" r="25" stroke="#007776" stroke-width="1.8" fill="#f3fbfa"/>
  <text x="488" y="121" text-anchor="middle" style="font:28px KaTeX_Main,serif" fill="#006e70">Σ</text>
  <path class="fc-wire" d="M513 112H590m-9-6 9 6-9 6"/>
  <rect x="592" y="72" width="220" height="80" rx="6" fill="#f5f0fa" stroke="#9677b8"/>
  <g fill="#674196" text-anchor="middle" font-weight="600">
    <text x="702" y="106">Remaining layers</text>
    <text x="702" y="131">and forecast head</text>
  </g>
</svg>

Within a history, $\alpha_{ij}$ weights tokens. Across histories, $w_k$ weights the first attention output including the residual connection.

</div>

<script setup>
import data from '/part-6/figures/sine.json'
const {freqs}=data.example
const sine=(f,j)=>Math.sin(2*Math.PI*f*.1*j)
const mini=(f,m)=>Array.from({length:146},(_,i)=>(7+i*188/145)+','+(m-15*sine(f,i/5))).join(' ')
</script>

<!--
**Notes**

- Each history creates its own queries, keys, attention weights and values. We average across histories with nonnegative weights that sum to one. This runs the expensive remainder just once. The subsequent layers are nonlinear, so averaging the attention outputs generally differs from averaging complete forecasts.
- The curves show the 5th, 50th and 95th posterior frequency percentiles for the previous window. The three paths illustrate the computation. The oracle uses 128 draws at evaluation.
- A single candidate equal to the observed history recovers standard attention.


**Sources**

- Project proposal, p. 2. Tim Rudolph, Uncertainty Is All You Need, p. 1.
- docs/models-and-samplers.md, Toy models. The model combines first attention states before running the first feed-forward network and remaining layers.
-->

---
class: astromer-ii fc fc-bench
clicks: 2
---

# Benchmarking Expected Attention

<div v-if="$clicks===0" class="fc-bayes">

The **oracle** uses Bayes’ rule with the known prior $p_0$ and noise variance $\sigma^2>0$.

$$
p_{\mathbf y}(f)\ \propto\ p_0(f)
 \exp\!\left(-\frac{\|\mathbf y-\mathbf x(f)\|_2^2}{2\sigma^2}\right).
$$

Numerical integration gives the **Bayes-optimal forecast** at each lead.

$$
a_h^\star(\mathbf y)=\int_0^3 \sin(2\pi f t_{n+h})\,p_{\mathbf y}(f)\,df
$$

For $Z_h=X_{n+h}+\nu_h$, assume independent noise with mean zero and variance $\tau_h^2$.

$$
R_h(a\mid\mathbf y)=
\underbrace{\operatorname{Var}(X_{n+h}\mid\mathbf y)+\tau_h^2}_{\text{conditional Bayes risk}}
+{\color{#006e70}\underbrace{(a-a_h^\star(\mathbf y))^2}_{\text{conditional excess risk}}}.
$$

</div>
<div v-else class="fc-results">
<ForecastChart kind="benchmark" />
<div v-if="$clicks===1" class="fc-compare">

$$
\text{Excess risk}=R(a)-R_{\mathrm B}
$$

<div class="fc-caption">

The right panel compares the mean of $K$ draws with the exact posterior mean. Bands show 95% confidence intervals across seeds.

</div>

</div>
<div v-else class="fc-reveal fc-remember">

### What do transformers remember?

For fixed $\sigma^2>0$, the posterior mean history $\mathbf m(\mathbf y)=\mathbb E[\mathbf X\mid\mathbf y]$ satisfies

$$
\mathbf m(\mathbf y)=\mathbf m(\mathbf y')\quad\Longrightarrow\quad p_{\mathbf y}=p_{\mathbf y'}.
$$

**Averaging attention can make the same information easier to use.**

</div>
</div>

<script setup>
import ForecastChart from '/part-6/ForecastChart.vue'
</script>

<!--
**Notes**

- For each frequency, the sine model gives the complete clean history x(f). Bayes’ rule weights its Gaussian likelihood by the truncated prior. Numerical quadrature gives the normalisation, forecast and conditional variance. A noisy future reading would add its variance to the minimum MSE.
- [click] Both panels use logarithmic risk axes. Average conditional risk over histories and seven leads to obtain R(a). Subtracting Bayes risk, the minimum of R, leaves the expected squared distance to the Bayes forecast. Standard sees the noisy history. The exact input uses numerical integration. The sample mean uses K posterior draws. Oracle UAA averages after the first attention sublayer.
- On the left, Oracle UAA uses 128 histories at evaluation. On the right, every K uses a separately trained model. This second experiment uses fresh sine windows with the same prior, encoder and split sizes at variance one. Its two horizontal references use the same test set as the curves. Bands are pointwise 95% Student t intervals for seed means.
- [click] Keep the prior, timestamps and positive noise variance fixed. The exact posterior mean of the whole history determines the frequency posterior. Appendices 8 and 9 prove this with two KL divergences. This statement concerns the exact expectation. Monte Carlo approximations can still lose information.
- A finite network may learn more easily from expected features. The proof establishes sufficiency. The observed gap gives evidence about how well the forecasters exploit that information.


**Sources**

- docs/signals-and-bayes-optimal-forecasts.md, Signal posteriors and Optimal forecasts. theory/proof_KL_div.txt, §§2–6.
- results/noisy_sine_forecasting/h7_std1_v20_n8192/main, levels 00–09. Arithmetic means of records.excess_risk over ten seeds, 1,638 test windows per level. Model dimension 64, two layers and one attention head.
- results/patchtst/followup_20261203/report/tables/sine_scores.csv, grid stage, excess column. The fixed-variance experiment uses five seeds at K = 4, 32 and 128 and three at K = 8, 16 and 64 and for both baselines. Eight independent banks of posterior draws per stochastic test evaluation.
-->

---
class: astromer-ii fc fc-sampler
clicks: 1
---

# Generalized Learned Conditional Sampler

<div v-if="$clicks===0" class="fc-identify">

Does end-to-end training on forecast MSE recover the true posterior?

<div class="fc-sampler-pair">
<div>

### Averaging over the posterior

$$
a_h^\star(\mathbf y)\approx\mathbb E\!\left[F_{\theta,h}(\mathbf X)\mid\mathbf Y=\mathbf y\right]
$$

</div>
<div>

### Learned conditional sampler

$$
q_\phi(\cdot\mid\mathbf y)=\sum_{k=1}^K w_k(\mathbf y)\,\delta_{\mathbf x_k(\mathbf y)}
$$

</div>
</div>

Distinct samplers can give the **same optimal forecast**.

</div>
<div v-else class="fc-track fc-reveal">
<ForecastChart kind="tracking" />
</div>

<div class="fc-transport">
  <svg viewBox="0 0 324 186" role="img" aria-label="A transport plan splits 60 percent of the posterior mass into two 30 percent flows. The remaining 40 percent splits equally to form the learned distribution of 30, 50 and 20 percent.">
    <text x="2" y="19" font-weight="600">Posterior <tspan class="fc-variable">P</tspan></text>
    <text x="322" y="19" text-anchor="end" font-weight="600">Sampler <tspan class="fc-variable">Q</tspan></text>
    <g fill="none" class="fc-mass">
      <path d="M68 51 C151 51 169 49 254 49" stroke="#00817b" stroke-width="21"/>
      <path d="M68 72 C151 72 169 96 254 96" stroke="#00817b" stroke-width="21"/>
      <path d="M68 133 C151 133 169 113.5 254 113.5" stroke="#724699" stroke-width="14"/>
      <path d="M68 147 C151 147 169 156 254 156" stroke="#724699" stroke-width="14"/>
    </g>
    <path d="M65 40.5v42 M65 126v28" stroke="#123b58" stroke-width="7"/>
    <path d="M257 38.5v21 M257 85.5v35 M257 149v14" stroke="#123b58" stroke-width="7"/>
    <g text-anchor="end"><text x="52" y="68">60%</text><text x="52" y="146">40%</text></g>
    <g><text x="271" y="55">30%</text><text x="271" y="109">50%</text><text x="271" y="162">20%</text></g>
  </svg>
  <div>

### Wasserstein distance

Let $P_N,Q_N$ approximate $P,Q$ on finer grids.

$$
\begin{aligned}
W_2^2(P,Q)
&=\lim_{N\to\infty}\,\min_{m\in\Pi(P_N,Q_N)}
\sum_{i,j} m_{ij}\,d_{ij}^2\\[5pt]
&=\min_{\gamma\in\Pi(P,Q)}
\iint\underbrace{\|\mathbf x-\mathbf z\|_2^2}_{d^2}\,
\underbrace{d\gamma(\mathbf x,\mathbf z)}_{dm}.
\end{aligned}
$$

  </div>
</div>

<script setup>
import ForecastChart from '/part-6/ForecastChart.vue'
</script>

<!--
**Notes**

- The unknown distribution is over complete histories. A conditional network returns K candidate trajectories and their weights. We fit the sampler and forecaster jointly, without supplying a noise variance to the sampler.
- Averaging forecasts over the true posterior gives the optimal forecast under the clean-predictor assumption. MSE determines only the conditional mean. For example, with an identity readout, a point mass at zero and equal mass at minus one and plus one both predict zero.
- For seven leads, the vector of posterior mean forecasts lies in the convex hull of the clean continuation vectors. By Carathéodory’s theorem, at most eight support points can match those seven means exactly. This concerns full forecast averaging and does not guarantee that the UAA architecture attains Bayes risk.
- The diagram shows one feasible transport plan. Each path width gives a transported probability mass. The admissible couplings have marginals P and Q. For discrete approximations converging in the second-moment Wasserstein metric, the weighted squared distances converge to the integral. A coupling need not have a density. The two incoming masses are illustrative. The minimum transport cost over all couplings defines the squared distance. For the actual comparison P is the posterior on clean histories and Q is the learned distribution.
- [click] The same Conditional UAA runs as in Figure 1 have six common checkpoints, from initialisation to epoch 20. Median distance rose from 3.75 to 13.07. Over that interval the median validation error relative to the Bayes forecast fell from 0.636 to 0.056. Individual runs reached their best checkpoints at different times. The drift is an empirical observation. The non-uniqueness argument is separate.


**Sources**

- Tim Rudolph, Uncertainty Is All You Need, p. 1. Project proposal, p. 1.
- results/noisy_sine_forecasting/h7_std1_v20_n8192/main, conditional_uaa_seed_*.posterior.npz, K = 16. Ten variances including zero, ten paired seeds, 128 fixed validation histories per run.
- theory/W2_explanation.txt, discrete transport and the continuous coupling measure.
- experiments/noisy_sine_forecasting/posterior_tracking/tracking.py, trajectory_distances. For each history take the square root of 30 times validation_wasserstein_squared to recover the Euclidean W₂. Average within each run, then take quartiles across runs. The validation excess risk averages squared deviations from the Bayes forecast over the seven leads.
-->

---
class: astromer-ii fc fc-risk
---

# How close do learned samplers get to Bayes?

<ForecastChart kind="risk" />

The standard transformer’s gap to Bayes risk falls by **35.4% with Conditional UAA**, **46.1% with Auxiliary UAA** and **94.7% with Oracle UAA**.

<div class="fc-caption">Shading shows pointwise 90% confidence intervals over ten paired seeds.</div>

<script setup>
import ForecastChart from '/part-6/ForecastChart.vue'
</script>

<!--
**Notes**

- An excess risk of zero means that a predictor matches the Bayes forecast. At each fixed variance the expectation is over histories and future targets. The chart estimates excess risk by subtracting the Bayes forecast’s test MSE from each model’s test MSE. The oracle remains closest at every positive variance. It has access to the true posterior and uses 128 candidate histories at evaluation.
- Conditional learns 16 candidates directly from forecast MSE. Auxiliary uses four and adds a training loss on a hidden block and the future. The two variants also differ in their candidate counts.
- The percentages compare the mean gap above Bayes. Divide the method’s mean excess by Standard’s mean excess, then subtract the ratio from one. They measure the share of reducible error removed.


**Sources**

- Tim Rudolph, Uncertainty Is All You Need, p. 2, §3 and Figure 1, redrawn in raw MSE units. The means and confidence bounds in results/patchtst/paper_20261205/report/figure-1.csv are multiplied by 0.5 and checked against figure-1-observations.csv. Percentages use the aggregate risks in sine-summary.json.
-->

---
class: astromer-ii fc fc-patch
---

# Outlook for PatchTST

PatchTST turns overlapping windows into tokens. UAA generates each candidate history **before patching**, so neighbouring patches share the same readings.

<div class="fc-patch-strip">
  <svg viewBox="0 0 816 115" role="img" aria-label="Overlapping patches become tokens. The shared encoder passes the token representations to the forecasting head.">
    <g v-for="(c,k) in colours" :key="k">
      <rect :x="5+61*k" :y="4+10*k" width="121" height="80" rx="4" :fill="c" fill-opacity=".07" :stroke="c" stroke-width="1.7"/>
    </g>
    <polyline :points="values.map((v,j)=>[10+j*10.5,53-24*v].join(',')).join(' ')" stroke="#42647b" stroke-width="1.7" fill="none"/>
    <circle v-for="(v,j) in values" :key="j" :cx="10+j*10.5" :cy="53-24*v" r="3.5" fill="#123b58"/>
    <path d="M258 55H295m-7-6 7 6-7 6 M434 55H475m-7-6 7 6-7 6 M624 55H665m-7-6 7 6-7 6" class="fc-wire"/>
    <g v-for="(c,k) in colours" :key="k">
      <rect v-for="j in 5" :key="j" :x="303+k*42+j*6.5" y="36" height="38" width="5.5" rx="1" :fill="c" :opacity=".44+.13*((2*j+k)%5)"/>
    </g>
    <text x="367" y="100" text-anchor="middle">Patch tokens</text>
    <rect x="483" y="22" width="133" height="66" fill="#e7f5f2" stroke="#40968c" rx="5"/>
    <rect x="673" y="22" width="140" height="66" fill="#f5f0fa" stroke="#9677b8" rx="5"/>
    <g text-anchor="middle" font-weight="600">
      <text x="550" y="50" fill="#006e70">Shared<tspan x="550" dy="23">encoder</tspan></text>
      <text x="743" y="50" fill="#674196">Forecasting<tspan x="743" dy="23">head</tspan></text>
    </g>
  </svg>
</div>

<img class="fc-paper-patch" src="./figures/patchtst-test-mse.svg" alt="Test MSE reductions relative to Standard PatchTST. On ILI, Conditional reduces MSE by 13.01% and Auxiliary by 15.84%. On Traffic the reductions are 4.69% and 4.96%."/>

<div class="fc-caption">Test MSE reduction relative to standard PatchTST on ILI and Traffic.</div>

<script setup>
const colours=['#007776','#724699','#be541e']
const values=Array.from({length:23},(_,j)=>.75*Math.sin(.63*j)+.3*Math.cos(1.7*j))
</script>

<!--
**Notes**

- PatchTST processes each channel separately with a shared encoder. All overlapping patches from one candidate see the same values wherever they overlap. Appendix 11 gives the merge point and the settings for each dataset.
- With observed data we lack a known Bayes limit, so the denominator is now Standard PatchTST’s test MSE. The two datasets are seven weekly influenza surveillance series and 862 hourly road sensors.
- Auxiliary reduces test MSE by 15.84% on ILI and 4.96% on Traffic. The comparison changes the candidate generator as well as the averaging step. It measures the benefit of the complete model.
- Return to the opening question. In the sine experiment, what the model could recover in principle and what it learned to use for forecasting were different questions.


**Sources**

- Tim Rudolph, Uncertainty Is All You Need, p. 2, §4 and Figure 2, reproduced from theory/UncertaintyIsAllYouNeed.pdf. The small patch diagram is schematic.
- docs/patchtst.md, Multivariate forecasting with PatchTST. Nie et al., A Time Series Is Worth 64 Words, ICLR 2023, §3.
-->
