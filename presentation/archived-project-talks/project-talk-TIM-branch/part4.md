---
theme: default
title: How well does ASTROMER recover the posterior?
colorSchema: light
transition: none
layout: default
class: a4 splits
fonts:
  sans: Inter
  local: [Inter]
---

# Which simulations count towards our results?

We use separate sets of stars for encoder training and neural posterior estimation (NPE).

| Stage | Simulated stars | Purpose |
|---|---:|---|
| Encoder training | 20,000 | Adapt ASTROMER to periodic signals |
| Encoder validation | 2,000 | Select the encoder checkpoint |
| NPE training | 50,000 | Fit the layer weights and posterior network |
| NPE validation | 5,000 | Select and evaluate the posterior network |
| Final test | 5,000 | Reserve for the final comparison |

<v-click>

We used 256 NPE validation stars to select the checkpoint.

**The results here cover the remaining 4,744 validation stars.**

</v-click>

<style>
.slidev-layout.a4 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a4 h1 { font-weight:650; font-size:36px; line-height:1.15; letter-spacing:-.035em; color:#123b58; margin:0 0 18px; }
.a4 p { line-height:1.4; opacity:1; margin:14px 0; }
.a4 strong { color:#006e70; font-weight:600; }
.a4 .small { color:#425f73; font-size:16px; line-height:1.38; }
.a4 table { width:100%; border-collapse:collapse; font-size:19px; margin:24px 0; }
.a4 th,.a4 td { border-bottom:1px solid #cad9e1; padding:11px 10px; line-height:1.32; text-align:left; }
.a4 th { color:#123b58; font-size:18px; font-weight:600; }
.a4 th:first-child,.a4 td:first-child { padding-left:0; }
.a4.splits td:nth-child(2),.a4.splits th:nth-child(2) { text-align:right; padding-right:30px; font-variant-numeric:tabular-nums; }
.a4.splits td,.a4.splits th { padding-top:9px; padding-bottom:9px; }
.a4.splits p {margin:10px 0;}
</style>

<!--
**Notes**

- Each star represents one independent simulation with its own sine and cosine coefficients. Both stages use the same simulator with separate random streams.
- We first train ASTROMER for reconstruction. During NPE training we freeze the resulting encoder. The smaller pilot run uses 1,024 of the 50,000 NPE training examples.
- [click] The first 256 validation stars determine which NPE checkpoint to keep. Rows 256 through 4,999 supply all comparisons in this section. We report validation results only.
- We have extracted features for the separate test set. Its scores do not enter this analysis.


**Sources**

- Project notebooks 02_dataset_generation.ipynb, split_sizes and child_seeds, 05_finetuning.ipynb, 07_npe_dataset.ipynb and 11_posterior_evaluation.ipynb, fit_full and assess.
-->

---
layout: default
class: a4 scale
---

# How much did the larger training run help?

We froze the baseline encoder **M0** and trained two Gaussian posterior networks.

| Validation measure | 1,024 simulations | 50,000 simulations |
|---|---:|---:|
| Mean posterior discrepancy (KL, in nats) | 6.933 | **2.926** |
| Median posterior discrepancy (KL) | 6.861 | **2.590** |
| Median area relative to the exact region | 887.1× | **13.3×** |
| Coverage of 90% regions | 93.9% | **88.2%** |

<div class="small">Lower KL means a closer match. An area ratio of 1 means the two regions have equal area.</div>

<v-click>

**Mean KL fell by 58%.** Why are the regions still so large if coverage is close to 90%?

</v-click>

<style>
.slidev-layout.a4 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a4 h1 { font-weight:650; font-size:36px; line-height:1.15; letter-spacing:-.035em; color:#123b58; margin:0 0 18px; }
.a4 p { line-height:1.4; opacity:1; margin:14px 0; }
.a4 strong { color:#006e70; font-weight:600; }
.a4 .small { color:#425f73; font-size:16px; line-height:1.38; }
.a4 table { width:100%; border-collapse:collapse; font-size:19px; margin:24px 0; }
.a4 th,.a4 td { border-bottom:1px solid #cad9e1; padding:11px 10px; line-height:1.32; text-align:left; }
.a4 th { color:#123b58; font-size:18px; font-weight:600; }
.a4 th:first-child,.a4 td:first-child { padding-left:0; }
.a4.scale table { margin:30px 0 16px; }
.a4.scale td,.a4.scale th { padding:13px 6px; }
.a4.scale td:not(:first-child),.a4.scale th:not(:first-child) { text-align:right; font-variant-numeric:tabular-nums; }
.a4.scale .small { margin-bottom:29px; }
</style>

<!--
**Notes**

- KL stands for Kullback–Leibler divergence. We compare the exact distribution with the one predicted for the same star and measure this discrepancy in nats. Zero means a perfect distributional match.
- For each star we divide the area of the estimated 90% ellipse by the exact ellipse area. The table reports the median of these ratios. Coverage counts the proportion of true parameter pairs that land inside their own estimated region.
- [click] Mean KL dropped by 57.8%. Both estimators use the same frozen M0 features and network architecture. The full run also made more optimizer updates. The pilot used metadata normalization statistics from the full training split.
- This compares two fits. It cannot isolate the causal effect of sample size alone.


**Sources**

- 11_posterior_evaluation.ipynb, assess results for M0, epochs 99 and 73. Mean KL values 6.9332 and 2.9257. Median KL values 6.8606 and 2.5896. Median area ratios 887.0834 and 13.344. Coverage at 90% equals 0.9389 and 0.8822.
- 08_gamma_training.ipynb, metadata normalization and debug loader. The change in mean KL is 100 × (1 − 2.9257 / 6.9332).
-->

---
layout: default
class: a4 metrics
---

<div class="adv">Advanced - optional</div>

# How do we score a posterior?

For one star, $p$ is the exact density and $q$ the estimate for the signal coefficients $\theta=(a,c)$. Each ellipse encloses 90% probability under its own distribution.

<div class="metric">
<div>

### Distributional error

$D_{\rm KL}$ measures the extra log loss under $q$.

</div>
<div>

$$
D_{\rm KL}(p\Vert q)=\int p(\theta)\log\!\frac{p(\theta)}{q(\theta)}\,d\theta
$$

</div>
</div>
<div class="metric">
<div>

### Relative area

$\Sigma_p$ and $\Sigma_q$ are the two Gaussian covariance matrices.

</div>
<div>

$$
\frac{\text{estimated area}}{\text{exact area}}
=\sqrt{\frac{\det\Sigma_q}{\det\Sigma_p}}
$$

</div>
</div>
<div class="metric">
<div>

### Empirical coverage

For star $n$, check whether its true pair $\theta_n^\star$ lies in its estimated ellipse $C_n$.

</div>
<div>

$$
\frac{1}{4\,744}\sum_{n=1}^{4\,744}
\underbrace{\mathbf 1\{\theta_n^\star\in C_n\}}_{\text{1 inside, 0 outside}}
$$

</div>
</div>

<style>
.slidev-layout.a4 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a4 h1 { font-weight:650; font-size:36px; line-height:1.15; letter-spacing:-.035em; color:#123b58; margin:0 0 18px; }
.a4 p { line-height:1.4; opacity:1; margin:14px 0; }
.a4 strong { color:#006e70; font-weight:600; }
.a4 .small { color:#425f73; font-size:16px; line-height:1.38; }
.a4.metrics .adv { float:right; font-size:16px; margin-top:9px; font-weight:600; color:#a4441a; }
.a4.metrics .metric { display:grid; grid-template-columns: .96fr 1.04fr; column-gap:22px; border-bottom:1px solid #d4e0e6; align-items:center; min-height:115px; }
.a4.metrics .metric:last-of-type { border-bottom:0; }
.a4.metrics .metric p { margin:5px 0; font-size:17px; line-height:1.32; }
.a4.metrics h3 { font-weight:600; font-size:21px; color:#123b58; margin:0; }
.a4.metrics .metric .katex-display { font-size:18px; margin:10px 0; }
</style>

<!--
**Notes**

- This slide can be skipped. Start with one star. The first metric compares the two full distributions. We average their log density ratio over the exact posterior. The direction matters.
- The determinant of a covariance matrix is the product of its eigenvalues. The area of a Gaussian ellipse scales with the square root of that product. The common probability level cancels in the ratio.
- The last metric asks a different question across all stars. We know each generating pair, so we can count how often the estimated ellipse contains it.
- Equal areas alone say nothing about whether the centres coincide. Coverage alone says nothing about how much we learned from each curve.


**Sources**

- 11_posterior_evaluation.ipynb, assess. The implementation evaluates forward KL between Gaussian distributions, exponentiates the entropy difference for the area ratio, and uses the two-dimensional Gaussian probability threshold for coverage.
-->

---
layout: default
class: a4 prior
---

# Can we get 90% coverage without using the data?

Imagine returning the same prior for every star, even after observing its light curve.

<div class="question">How often would that region contain the true coefficients?</div>

<v-click>

| Method | Coverage of 90% regions | Median area relative to exact |
|---|---:|---:|
| Prior alone | **89.5%** | 3,383× |
| M0 with 50,000 simulations | 88.2% | 13.3× |
| Exact posterior | 90.3% | 1× |

<div class="small">All three methods use the same 4,744 simulated stars.</div>

</v-click>

<v-click>

**Coverage alone cannot tell us what the network learned from a light curve.**

</v-click>

<style>
.slidev-layout.a4 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a4 h1 { font-weight:650; font-size:36px; line-height:1.15; letter-spacing:-.035em; color:#123b58; margin:0 0 18px; }
.a4 p { line-height:1.4; opacity:1; margin:14px 0; }
.a4 strong { color:#006e70; font-weight:600; }
.a4 .small { color:#425f73; font-size:16px; line-height:1.38; }
.a4 table { width:100%; border-collapse:collapse; font-size:19px; margin:24px 0; }
.a4 th,.a4 td { border-bottom:1px solid #cad9e1; padding:11px 10px; line-height:1.32; text-align:left; }
.a4 th { color:#123b58; font-size:18px; font-weight:600; }
.a4 th:first-child,.a4 td:first-child { padding-left:0; }
.a4.prior .question { font-size:23px; font-weight:600; color:#123b58; margin:29px 0 19px; }
.a4.prior .small {margin-bottom:30px;}
.a4.prior table { margin:20px 0 13px; }
.a4.prior td:not(:first-child),.a4.prior th:not(:first-child) { text-align:right; font-variant-numeric:tabular-nums; }
.a4.prior td {padding:12px 10px;}
</style>

<!--
**Notes**

- Ask for a prediction before revealing the table. A 90% region of the prior contains 90% of the pairs we draw from that prior in expectation. The estimator could ignore every measurement.
- [click] The prior alone covers 4,245 pairs. The exact posterior covers 4,284. Sampling variation explains why neither count is exactly 90% of 4,744.
- A high coverage rate can coexist with very broad regions. A method can also be overconfident on some stars and underconfident on others.
- [click] The prior uses no observations, yet its empirical coverage happens to be closer to 90% than M0’s. That is why we also check the sizes and locations of the regions.


**Sources**

- Control calculated from M0 npe_val.npz, rows 256 onward, using theta, posterior_means and posterior_covs. The simulator prior is the bivariate standard normal. Its 90% region contains a pair when the sum of squares of the two coefficients is at most −2 log(0.1).
- Exact coverage uses the same threshold for squared Mahalanobis distance to the exact mean. The median prior-to-exact area ratio is 3,382.961. M0 metrics come from 11_posterior_evaluation.ipynb, assess.
-->

---
layout: default
class: a4 ellipses
---

# What does M0 infer for individual stars?

Each plot shows 90% regions for the sine coefficient $a$ and cosine coefficient $c$.

<div class="legend">
<span class="blue">M0 estimate (50,000)</span>
<span class="ink">Exact posterior</span>
<span class="truth">× &nbsp;True pair</span>
<label @click.stop @pointerdown.stop @keydown.stop><input type="checkbox" v-model="pilot"> Show pilot run (1,024)</label>
</div>

<div class="plots">
<svg v-for="star in stars" :key="star.id" viewBox="0 0 280 266" role="img" :aria-label="star.level + ' validation example, curve ' + star.id">
  <text x="140" y="18" class="big" text-anchor="middle">{{ star.level }}</text>
  <text x="140" y="38" text-anchor="middle">Mean uncertainty {{ star.sig.toFixed(3) }}</text>
  <g v-for="frac in [-1,0,1]" :key="frac">
    <line class="grid" :x1="152+frac*80" :x2="152+frac*80" y1="48" y2="224"/>
    <line class="grid" x1="64" x2="240" :y1="136-frac*80" :y2="136-frac*80"/>
    <text class="axis" :x="152+frac*80" y="242" text-anchor="middle">{{ tick(star,0,frac) }}</text>
    <text class="axis" x="58" :y="141-frac*80" text-anchor="end">{{ tick(star,1,frac) }}</text>
  </g>
  <path v-if="pilot" :d="ellipse(star,star.small)" fill="none" stroke="#b74817" stroke-dasharray="5 3" stroke-width="2.1"/>
  <path :d="ellipse(star,star.full)" fill="#1f77b4" fill-opacity=".07" stroke="#176baa" stroke-width="2.5"/>
  <path :d="ellipse(star,star.exact)" fill="none" stroke="#14242e" stroke-width="2.1"/>
  <path :transform="'translate('+xy(star,star.truth).join(',')+')'" d="M-4 -4 L4 4 M-4 4 L4 -4" stroke="#be2f22" stroke-width="1.8" />
  <text x="152" y="262" text-anchor="middle" font-style="italic">a</text>
  <text x="5" y="141" font-style="italic">c</text>
</svg>
</div>

<div class="small" v-if="pilot"><span class="orange">Dashed orange</span> shows the smaller fit. Axes expand to fit both estimates.</div>
<div class="small" v-else>Compare regions within each plot. Blue outlines approximate the saved M0 contours.</div>

**M0 gives the low-noise star a much wider region than the exact posterior.**

<script setup>
import { ref } from 'vue'
const pilot = ref(false)
// Each ellipse uses [centre a, centre c, first 2-vector, second 2-vector].
// The full-run outlines are digitized for display only. They never enter the scores.
const stars = [
  {
    "id": 511,
    "level": "Low noise",
    "sig": 0.079,
    "truth": [
      0.03410819,
      -1.97683118
    ],
    "exact": [
      0.02961981,
      -1.97468548,
      0.01112892,
      -0.0006946,
      0.0,
      0.01077837
    ],
    "full": [
      0.00631,
      -2.0111,
      0.27577,
      -0.04108,
      0,
      0.17256
    ],
    "small": [
      -1.21181524,
      0.10248631,
      2.51609403,
      -0.61965944,
      0.0,
      3.66710443
    ]
  },
  {
    "id": 1338,
    "level": "Medium noise",
    "sig": 0.27,
    "truth": [
      -0.65731145,
      1.7099539
    ],
    "exact": [
      -0.63980868,
      1.69230165,
      0.03616199,
      -0.00042355,
      0.0,
      0.03589135
    ],
    "full": [
      -0.6394,
      1.7096,
      0.24977,
      0.10145,
      0,
      0.13266
    ],
    "small": [
      0.03864112,
      0.88339359,
      1.20245395,
      -0.23928011,
      0.0,
      2.21454805
    ]
  },
  {
    "id": 579,
    "level": "High noise",
    "sig": 0.875,
    "truth": [
      1.60395255,
      0.2515537
    ],
    "exact": [
      1.5679638,
      0.2937182,
      0.11743026,
      -0.01114192,
      0.0,
      0.12439767
    ],
    "full": [
      1.62142,
      0.42848,
      0.22672,
      0.00493,
      0,
      0.28524
    ],
    "small": [
      1.04552865,
      0.49402559,
      1.0362291,
      0.44707775,
      0.0,
      1.36460718
    ]
  }
]
const frames = {511: [0,-2,0.32], 1338: [-0.64,1.70,0.29], 579: [1.60,0.40,0.34]}
const frame = star => pilot.value ? [0,0,4] : frames[star.id]
function tick(star,k,f) {
  const box=frame(star)
  return (box[k]+f*box[2]).toFixed(pilot.value?0:2).replace('-', '−')
}
function xy(star,p) {
  const [a,c,r]=frame(star)
  return [152+(p[0]-a)*80/r,136 - (p[1] - c) * 80 / r]
}
function ellipse(star,e) {
  return Array.from({length:121},(_,i)=>{
    const t=2*Math.PI*i/120, x=Math.cos(t), y=Math.sin(t)
    const p=[e[0]+e[2]*x+e[4]*y,e[1]+e[3]*x+e[5]*y]
    return (i?'L':'M')+xy(star,p).join(' ')
  }).join(' ')+'Z'
}
</script>

<style>
.slidev-layout.a4 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a4 h1 { font-weight:650; font-size:36px; line-height:1.15; letter-spacing:-.035em; color:#123b58; margin:0 0 18px; }
.a4 p { line-height:1.4; opacity:1; margin:14px 0; }
.a4 strong { color:#006e70; font-weight:600; }
.a4 .small { color:#425f73; font-size:16px; line-height:1.38; }
.a4 svg { display:block; font-family:Inter,Arial,sans-serif; }
.a4 svg text { font-size:15px !important; fill:#3b5b71; font-variant-numeric:tabular-nums; }
.a4 svg text.big { font-size:17px !important; fill:#123b58; font-weight:600; }
.a4 svg text.axis { font-size:14px !important; fill:#456175; }
.a4 svg .grid { stroke:#d6e0e6; stroke-width:1; }
.a4 .teal { color:#007776; font-weight:600; }
.a4 .orange { color:#b74817; font-weight:600; }
.a4 .blue { color:#176baa; font-weight:600; }
.a4.ellipses .plots { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:10px 0 8px; }
.a4.ellipses .plots svg { width:100%; }
.a4.ellipses .legend { display:flex; gap:31px; align-items:center; font-size:17px; margin:13px 0 10px; }
.a4.ellipses .ink { color:#14242e; font-weight:600; }
.a4.ellipses .truth { color:#be2f22; font-weight:600; }
.a4.ellipses label { margin-left:auto; cursor:pointer; }
.a4.ellipses input { accent-color:#b74817; vertical-align:middle; width:17px; height:17px; }
.a4.ellipses p { margin:12px 0; }
</style>

<!--
**Notes**

- The three stars are curves 511, 1338 and 579. We selected the 10th, 50th and 90th percentiles of mean reported uncertainty, independently of posterior quality. Both axes measure the signal coefficients in magnitudes.
- The blue line is the estimate after training on 50,000 simulations. Look within each panel because the zoom differs between stars. The exact ellipse in the left panel is tiny.
- Switch on the smaller fit. The axes expand to the same scale across panels so the orange outlines fit. Switch it off again before comparing the smaller regions.
- Each cross marks a generating pair. Its distance from an ellipse centre is only one part of the comparison. Notice the difference in tilt for the middle star.


**Sources**

- 11_posterior_evaluation.ipynb, show_posteriors. Blue 90% outlines were digitized from the original validation plot using the axis ticks and fitted ellipses. Their coordinates are approximate. All reported full-run metrics use the original numerical notebook output.
- Exact ellipses use posterior_means and posterior_covs in npe_val.npz. Pilot ellipses come from the 1,024-example model.pt checkpoint evaluated on the same features using GaussianNPE. The reproduced pilot mean KL is 6.93324 nats.
-->

---
layout: default
class: a4 noise
---

# Where does M0 struggle most?

We sorted stars by their average reported error bar. Each group contains 1,186 stars.

<div class="small">Mean KL in nats for the full M0 fit. Lower is better.</div>

<svg viewBox="0 0 860 225" role="img" aria-label="Mean KL falls from 4.524 for the most precise quarter of measurements to 1.662 for the least precise quarter.">
  <g v-for="n in [0,1,2,3,4,5]" :key="n">
    <line :x1="185+n*121" :x2="185+n*121" y1="6" y2="193" class="grid"/>
    <text :x="185+n*121" y="214" text-anchor="middle">{{ n }}</text>
  </g>
  <g v-for="(group,i) in groups" :key="group.label" :transform="'translate(0,'+(16+47*i)+')'">
    <text x="165" y="19" text-anchor="end" class="big">{{ group.label }}</text>
    <rect x="185" y="0" :width="group.value*121" height="27" :fill="i===0 ? '#006e70' : '#5f8fa9'"/>
    <text :x="197+group.value*121" y="19" class="big">{{ group.value.toFixed(3) }}</text>
  </g>
</svg>

<v-click>

**M0 struggles most when the measurements are most precise.**

The median exact 90% region covers 91 times as much area in the highest noise group as in the lowest.

</v-click>

<script setup>
const groups = [
  {label:'Lowest noise',value:4.524},
  {label:'Lower middle',value:3.264},
  {label:'Upper middle',value:2.254},
  {label:'Highest noise',value:1.662}
]
</script>

<style>
.slidev-layout.a4 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a4 h1 { font-weight:650; font-size:36px; line-height:1.15; letter-spacing:-.035em; color:#123b58; margin:0 0 18px; }
.a4 p { line-height:1.4; opacity:1; margin:14px 0; }
.a4 strong { color:#006e70; font-weight:600; }
.a4 .small { color:#425f73; font-size:16px; line-height:1.38; }
.a4 svg { display:block; font-family:Inter,Arial,sans-serif; }
.a4 svg text { font-size:15px !important; fill:#3b5b71; font-variant-numeric:tabular-nums; }
.a4 svg text.big { font-size:17px !important; fill:#123b58; font-weight:600; }
.a4 svg text.axis { font-size:14px !important; fill:#456175; }
.a4 svg .grid { stroke:#d6e0e6; stroke-width:1; }
.a4 .teal { color:#007776; font-weight:600; }
.a4 .orange { color:#b74817; font-weight:600; }
.a4 .blue { color:#176baa; font-weight:600; }
.a4.noise svg {width:100%; margin:8px 0 13px;}
.a4.noise p {margin:10px 0;}
.a4.noise .small {margin-top:18px;}
</style>

<!--
**Notes**

- For each light curve, average the reported standard deviations across observations. Sort by this average and divide into four equal groups. The chart shows the average discrepancy between the exact posterior and the full M0 estimate in each group.
- [click] Imagine aiming at a target that gets smaller. A small shift in the estimated centre can matter more when the exact region is tight. The estimated width also matters.
- These groups contain different stars. The trend alone cannot establish how much of the discrepancy comes from discarding the error bars. We will change only those bars in a separate experiment.


**Sources**

- 11_posterior_evaluation.ipynb, assess and the full M0 output for KL by noise quartile.
- Exact 90% ellipse areas calculated from the validation covariance matrices in npe_val.npz, rows 256 onward. The group medians in squared magnitudes are 0.000424, 0.001933, 0.008658 and 0.038484. The last divided by the first is approximately 90.8.
-->

---
layout: default
class: a4 history
---

# Can the reconstruction curves tell us who wins?

Both encoders learned to predict magnitudes more accurately during training.

<div class="linekey">
<span>Root mean squared error in magnitudes</span>
<span class="teal">Training</span>
<span class="orange">Validation</span>
</div>

<div class="logs">
<svg v-for="run in logs" :key="run.title" viewBox="0 0 420 240" role="img" :aria-label="run.title + ' reconstruction error over 30 epochs'">
  <text x="220" y="18" text-anchor="middle" class="big">{{ run.title }}</text>
  <g v-for="y in [0,0.25,0.5,0.75,1]" :key="y">
    <line x1="47" x2="394" :y1="ypos(y)" :y2="ypos(y)" class="grid"/>
    <text x="38" :y="ypos(y)+5" text-anchor="end" class="axis">{{ y.toFixed(2) }}</text>
  </g>
  <g v-for="i in [1,5,10,15,20,25,30]" :key="i">
    <text :x="xpos(i)" y="208" text-anchor="middle" class="axis">{{ i }}</text>
  </g>
  <polyline v-for="(line,i) in run.trace" :key="i" :points="points(line)" fill="none" :stroke="i===0 ? '#007776' : '#b74817'" stroke-linecap="round" stroke-linejoin="round" :stroke-dasharray="i===1 ? '6 4' : undefined" stroke-width="2.8"/>
  <text x="220" y="233" text-anchor="middle">Epoch</text>
</svg>
</div>

<v-click>

**M0 and M1 hid the target magnitudes differently.** We cannot use these curves to isolate the effect of supplying error bars.

</v-click>

<script setup>
// Each entry contains 30 training values followed by 30 validation values.
const logs = [
  {title:'M0 · Baseline',trace:[[0.5786, 0.5653, 0.5244, 0.4759, 0.4388, 0.4138, 0.394, 0.3826, 0.3753, 0.3685, 0.3633, 0.3582, 0.3548, 0.3503, 0.3483, 0.3445, 0.3433, 0.3408, 0.3385, 0.338, 0.3352, 0.3353, 0.3341, 0.3312, 0.3313, 0.33, 0.3305, 0.3275, 0.3265, 0.3268], [0.5667, 0.5403, 0.4824, 0.4405, 0.4142, 0.3648, 0.3471, 0.3436, 0.3319, 0.3217, 0.3161, 0.3097, 0.3049, 0.3005, 0.2951, 0.2991, 0.2948, 0.2908, 0.2924, 0.2839, 0.2862, 0.2835, 0.2848, 0.2819, 0.2843, 0.2832, 0.2785, 0.2776, 0.2784, 0.2811]]},
  {title:'M1 · Uncertainty embedding',trace:[[1.0531, 0.9206, 0.7727, 0.6785, 0.6435, 0.6234, 0.6107, 0.6006, 0.5937, 0.5879, 0.5828, 0.579, 0.5752, 0.572, 0.5679, 0.567, 0.5642, 0.5617, 0.5611, 0.5577, 0.5565, 0.556, 0.5542, 0.5529, 0.5526, 0.5516, 0.551, 0.5496, 0.5488, 0.5472], [0.941, 0.7368, 0.5691, 0.5344, 0.5153, 0.5166, 0.5091, 0.4972, 0.5025, 0.4936, 0.4943, 0.4928, 0.4878, 0.4859, 0.4842, 0.4832, 0.4834, 0.4808, 0.4808, 0.4767, 0.4794, 0.4802, 0.4781, 0.4766, 0.4788, 0.4794, 0.4792, 0.4787, 0.4765, 0.4747]]}
]
const xpos = epoch => 47 + (epoch - 1) * 347 / 29
const ypos = value => 186 - 140 * value
const points = line => line.map((y,i)=>xpos(i+1)+','+ypos(y)).join(' ')
</script>

<style>
.slidev-layout.a4 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a4 h1 { font-weight:650; font-size:36px; line-height:1.15; letter-spacing:-.035em; color:#123b58; margin:0 0 18px; }
.a4 p { line-height:1.4; opacity:1; margin:14px 0; }
.a4 strong { color:#006e70; font-weight:600; }
.a4 .small { color:#425f73; font-size:16px; line-height:1.38; }
.a4 svg { display:block; font-family:Inter,Arial,sans-serif; }
.a4 svg text { font-size:15px !important; fill:#3b5b71; font-variant-numeric:tabular-nums; }
.a4 svg text.big { font-size:17px !important; fill:#123b58; font-weight:600; }
.a4 svg text.axis { font-size:14px !important; fill:#456175; }
.a4 svg .grid { stroke:#d6e0e6; stroke-width:1; }
.a4 .teal { color:#007776; font-weight:600; }
.a4 .orange { color:#b74817; font-weight:600; }
.a4 .blue { color:#176baa; font-weight:600; }
.a4.history .linekey {display:flex; align-items:center; gap:32px; font-size:17px; margin:26px 0 15px;}
.a4.history .linekey span:first-child {margin-right:auto;}
.a4.history .linekey .teal::before,.a4.history .linekey .orange::before {content:""; display:inline-block; width:33px; border-top:3px solid currentColor; vertical-align:middle; margin-right:8px;}
.a4.history .linekey .orange::before {border-top-style:dashed;}
.a4.history .logs {display:grid; grid-template-columns:1fr 1fr; gap:20px; margin-bottom:22px;}
.a4.history .logs svg {width:100%;}
</style>

<!--
**Notes**

- Each epoch is one pass through the reconstruction training set. The curves show the root mean squared errors printed during the original runs. They serve as training diagnostics. A logged validation number can reflect the last batch, so we should recompute scores over all validation stars with fixed masks.
- [click] In the M0 input path, a magnitude selected for hiding could still influence the output. The M1 setup explicitly replaces that magnitude with a learned token. This changes the task.
- Even a fair reconstruction comparison would leave our question about posterior quality open. We need to evaluate the posterior networks directly.


**Sources**

- 05_finetuning.ipynb and 10_finetune_variants.ipynb, training and validation RMSE from the 30 epoch logs for M0 and M1 respectively.
- 09_uncertainty_embedding(1).ipynb, hidden-input perturbation checks. 10_finetune_variants_ready.ipynb, sections on masking and fixed validation evaluation.
-->

---
layout: default
class: a4 evidence
---

# Which encoders can we evaluate so far?

So far, only **M0** has a posterior score on the 4,744 validation stars.

| Encoder | What we have checked | Posterior comparison |
|---|---|---|
| M0 · Baseline | Fitted two posterior networks | Full fit, mean KL of 2.926 |
| M1 · Embedding | Trained the encoder for 30 epochs | Pending |
| M2 · Value gating | Defined how errors scale the values | Pending |

<v-click>

**One question we can answer today**

How much should the posterior change if we enlarge only the error bars?

</v-click>

<style>
.slidev-layout.a4 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a4 h1 { font-weight:650; font-size:36px; line-height:1.15; letter-spacing:-.035em; color:#123b58; margin:0 0 18px; }
.a4 p { line-height:1.4; opacity:1; margin:14px 0; }
.a4 strong { color:#006e70; font-weight:600; }
.a4 .small { color:#425f73; font-size:16px; line-height:1.38; }
.a4 table { width:100%; border-collapse:collapse; font-size:19px; margin:24px 0; }
.a4 th,.a4 td { border-bottom:1px solid #cad9e1; padding:11px 10px; line-height:1.32; text-align:left; }
.a4 th { color:#123b58; font-size:18px; font-weight:600; }
.a4 th:first-child,.a4 td:first-child { padding-left:0; }
.a4.evidence table {margin:32px 0 37px;}
.a4.evidence th,.a4.evidence td {padding:16px 8px; font-size:18px;}
.a4.evidence td:first-child,.a4.evidence th:first-child {padding-left:0; min-width:196px; font-weight:600;}
.a4.evidence td:last-child {width:30%;}
.a4.evidence p strong {font-size:22px;}
</style>

<!--
**Notes**

- M0 is the only encoder for which we have an evaluated posterior network. The full fit used 50,000 simulations. We also have training logs for the M1 reconstruction task.
- Notebook 11 reports that it is waiting for both M1 and M2 features. We therefore cannot rank the three encoders by posterior quality.
- [click] We can still test a precise prediction from the opening example. Take one observation sequence and change only its reported measurement errors.


**Sources**

- 11_posterior_evaluation.ipynb, per-encoder evaluation output and feature availability checks.
- 09_uncertainty_embedding(1).ipynb, checks of the M1 projection at initialization. 10_finetune_variants.ipynb, M1 training history. 10_finetune_variants_ready.ipynb, M2 value gating definition.
-->

---
layout: default
class: a4 rescale
---

# Back to our star with tenfold error bars

We keep the times and magnitudes of the middle star fixed. Only the error bars change.

<div class="experiment">
<svg viewBox="0 0 406 313" role="img" aria-label="Estimated and exact 90% regions for the sine coefficient a and cosine coefficient c. The blue M0 estimate stays fixed when reported errors grow.">
  <g v-for="i in [-2,-1,0,1,2]" :key="i">
    <line class="grid" :x1="213+i*61" :x2="213+i*61" y1="10" y2="270"/>
    <line class="grid" x1="83" x2="343" :y1="140-i*61" :y2="140-i*61"/>
    <text :x="213+i*61" y="288" text-anchor="middle" class="axis">{{ (-0.65+i*0.2).toFixed(2).replace('-','−') }}</text>
    <text x="75" :y="145-i*61" text-anchor="end" class="axis">{{ (1.65+i*0.2).toFixed(2) }}</text>
  </g>
  <path :d="outline(baseline)" fill="#176baa" fill-opacity=".09" stroke="#176baa" stroke-width="2.7"/>
  <path :d="outline(posterior)" fill="none" stroke="#14242e" stroke-width="2.5"/>
  <text x="213" y="308" text-anchor="middle" font-style="italic">a</text>
  <text x="16" y="145" font-style="italic">c</text>
</svg>
<div class="controls" @click.stop @pointerdown.stop @keydown.stop>
<div class="adjust"><label for="a4-noise">Error bar multiplier</label><b>{{ r.toFixed(1) }}×</b></div>
<input id="a4-noise" type="range" min="1" max="10" step="0.1" v-model.number="r">
<div class="presets"><button v-for="v in [1,2,10]" :key="v" @click="r=v">{{ v===1 ? 'Original' : v+'×' }}</button></div>
<div class="caption">Area of each 90% region relative to its original area</div>
<div class="reading ink">Exact posterior <b class="factor">{{ change.toFixed(1) }}×</b></div>
<div class="reading blue">M0 estimate <b>1.0×</b></div>
<div class="small">The blue outline approximates the saved M0 contour.</div>
</div>
</div>

**M0 gives the same answer at every setting.** It never receives the error bars.

<script setup>
import {computed,ref} from 'vue'
const r = ref(10)
const baseline = [-0.6394, 1.7096, 0.24977, 0.10145, 0, 0.13266]
// For curve 1338, G is the weighted design cross-product and b is the
// weighted product of the design and the data. The prior covariance is I.
// After rescaling the errors by r, the exact covariance is s (G + s I)^(-1)
// and the posterior mean is (G + s I)^(-1) b, where s = r squared.
function reference(multiplier) {
  const s = multiplier ** 2
  const u = s + 3521.09834862, v = 41.87158439, w = s + 3573.91769814
  const b0 = -2182.60973863, b1 = 6023.04931294
  const det = u*w - v*v
  const a = (w*b0 - v*b1)/det, c = (u*b1 - v*b0)/det
  const l11 = Math.sqrt(s*w/det), l21 = -s*v/det/l11
  const l22 = Math.sqrt(s*u/det - l21*l21)
  const k = Math.sqrt(-2*Math.log(0.1))
  return [a,c,k*l11,k*l21,0,k*l22]
}
const posterior = computed(()=>reference(r.value))
const initial = reference(1)
const change = computed(()=>posterior.value[2]*posterior.value[5]/(initial[2]*initial[5]))
function outline(e){
  return Array.from({length:121},(_,i)=>{
    const t = 2*Math.PI*i/120, x = Math.cos(t), y = Math.sin(t)
    const a = e[0] + e[2]*x + e[4]*y, c = e[1] + e[3]*x + e[5]*y
    const u = 213 + 305 * (a + 0.65), v = 140 + 305 * (1.65 - c)
    return (i?'L':'M') + u + ' ' + v
  }).join(' ')+'Z'
}
</script>

<style>
.slidev-layout.a4 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a4 h1 { font-weight:650; font-size:36px; line-height:1.15; letter-spacing:-.035em; color:#123b58; margin:0 0 18px; }
.a4 p { line-height:1.4; opacity:1; margin:14px 0; }
.a4 strong { color:#006e70; font-weight:600; }
.a4 .small { color:#425f73; font-size:16px; line-height:1.38; }
.a4 svg { display:block; font-family:Inter,Arial,sans-serif; }
.a4 svg text { font-size:15px !important; fill:#3b5b71; font-variant-numeric:tabular-nums; }
.a4 svg text.big { font-size:17px !important; fill:#123b58; font-weight:600; }
.a4 svg text.axis { font-size:14px !important; fill:#456175; }
.a4 svg .grid { stroke:#d6e0e6; stroke-width:1; }
.a4 .teal { color:#007776; font-weight:600; }
.a4 .orange { color:#b74817; font-weight:600; }
.a4 .blue { color:#176baa; font-weight:600; }
.a4.rescale .experiment {display:grid; grid-template-columns:415px 1fr; align-items:center; gap:25px; margin-top:17px;}
.a4.rescale svg {width:100%;}
.a4.rescale .controls {padding-right:15px;}
.a4.rescale .adjust,.a4.rescale .reading,.a4.rescale .presets {display:flex; justify-content:space-between; align-items:center; font-variant-numeric:tabular-nums;}
.a4.rescale .adjust {font-size:21px; color:#006e70; font-weight:600;}
.a4.rescale input {width:100%; margin:14px 0 6px; accent-color:#007776; cursor:pointer; display:block;}
.a4.rescale button {color:#006e70; text-decoration:underline; text-underline-offset:3px; font-size:16px; padding:2px; cursor:pointer;}
.a4.rescale .caption {font-size:16px; color:#425f73; line-height:1.3; margin:20px 0 7px;}
.a4.rescale .reading {border-top:1px solid #ccdbe2; padding:6px 0; font-size:20px;}
.a4.rescale .ink {color:#14242e; font-weight:600;}
.a4.rescale .small {font-size:15px; margin-top:10px;}
.a4.rescale p {margin:12px 0;}
</style>

<!--
**Notes**

- Start with Original, then double the measurement errors. The exact 90% region grows to about four times its original area. At ten times the errors, it grows to 97.3 times the original area. The axes show the sine coefficient a and cosine coefficient c.
- Both displayed ratios compare a method with itself at the original setting. They do not compare M0 with the exact posterior. The exact posterior also moves slightly towards the prior mean as the observations become less informative.
- The frozen M0 features and the observed time and magnitude means stay fixed. Its deterministic posterior network therefore returns exactly the same distribution at every setting. The outline is approximate, but this invariance follows from the inputs alone.
- This is a sensitivity experiment for a fixed curve. The larger error bars may lie outside the training distribution. This experiment does not measure how frequently such pairs occur or how well M1 and M2 perform.


**Sources**

- Validation curve 1338 from npe_val.npz and the periodic_v1 simulator with a standard Gaussian prior. The weighted design cross-product equals the original posterior precision minus the identity matrix. Multiplying the original precision by the original posterior mean recovers the weighted data vector.
- M0 outline digitized from 11_posterior_evaluation.ipynb, show_posteriors. Notebook 08_gamma_training.ipynb defines the mean time and magnitude inputs used alongside the pooled representations.
-->
