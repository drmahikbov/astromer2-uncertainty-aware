---
class: astromer-ii enc-app enc-pos
---

<div class="enc-apptag">Appendix 1 of 6</div>

# How does a vector encode position?

At position $i$, add a vector $\mathbf p_i$ to the token embedding. In a sinusoidal encoding, each pair of coordinates uses a different frequency.

$$
p_{i,2r}=\sin(\omega_r i),\qquad
p_{i,2r+1}=\cos(\omega_r i),\qquad
\omega_r=10000^{-2r/d}
$$

<div class="enc-plot-key"><strong>Sine</strong><b>Cosine</b><span>First two pairs for d = 8</span></div>

<svg viewBox="0 0 792 161" width="100%" role="img" aria-label="Sine and cosine coordinates sampled at positions zero to twenty. The first pair varies faster than the second.">
  <g v-for="(rate,r) in [1,0.1]" :key="r" :transform="'translate(0,'+(34+62*r)+')'">
    <text x="0" y="6" fill="#123b58">Pair {{r+1}}</text>
    <path d="M80 0 H772" stroke="#cad9e1"/>
    <g v-for="(fn,k) in [Math.sin,Math.cos]" :key="k" :stroke="k?'#b74817':'#007776'">
      <polyline :points="wave(fn,rate)" stroke-width="2" fill="none"/>
      <circle v-for="i in 21" :key="i" :cx="86+34*(i-1)" :cy="-22*fn((i-1)*rate)" r="3.4" :fill="k?'#b74817':'#007776'" stroke="white" stroke-width=".8"/>
    </g>
  </g>
  <g fill="#425f73" text-anchor="middle">
    <text v-for="i in [0,5,10,15,20]" :key="i" :x="86+34*i" y="139">{{i}}</text>
    <text x="426" y="159">Token position</text>
  </g>
</svg>

ASTROMER uses **centred observation times** $t_i-\bar t$ to encode irregular gaps.

<script setup>
const wave = (fn,rate) => Array.from({length:201},(_,i)=>[86+3.4*i,-22*fn(rate*i/10)].join(',')).join(' ')
</script>

<!--
**Notes**

- For an even embedding width d, the pair index r runs from zero to d/2 minus one. Read vertically through both rows at a single position. Those four coordinates form part of its position vector.
- The first pair rotates by one radian per step and the second by a tenth of a radian. Moving a fixed number of steps rotates each pair by a fixed angle.
- ASTROMER uses a sinusoidal map of the centred time. The exact frequency schedule in the equation describes the original transformer.


**Sources**

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3.5. The curves evaluate the displayed formula with d = 8 and r = 0, 1.
- ASTROMER fork, src/data/preprocessing.py and src/layers/encoders.py, standardize and Encoder.input_format.
-->

---
class: astromer-ii enc-app enc-heads
---

<div class="enc-apptag">Appendix 2 of 6</div>

# What does multi-head attention add?

Each head learns its own query, key and value maps.

<div class="enc-head-title">Illustrative attention weights for “chased”</div>
<div class="enc-heat">
<div></div><div v-for="word in ['The','dog','chased','the','cat']" :key="word">{{word}}</div>
<template v-for="(row,h) in headWeights" :key="h">
  <div>Head {{ h+1 }}</div>
  <div v-for="(a,j) in row" :key="j" :style="{background:'rgba(0,110,112,'+a/.65+')',color:a>.4?'white':'#123b58'}">{{a.toFixed(2)}}</div>
</template>
</div>

Each head forms a message. A learned projection combines the messages.

$$
\mathbf o_i^{(h)}=\sum_j\alpha_{ij}^{(h)}\mathbf v_j^{(h)},\qquad
\mathbf a_i=W_O\,\mathrm{concat}\big(\mathbf o_i^{(1)},\ldots,\mathbf o_i^{(H)}\big)
$$

ASTROMER joins **four 64-feature messages** into a vector of length 256.

<script setup>
const headWeights = [[.04,.60,.08,.04,.24],[.05,.17,.08,.08,.62]]
</script>

<!--
**Notes**

- For “chased”, the first head favours “dog” and the second favours “cat”. Read each row separately. Its softmax runs over all five source words, so it sums to one. Every head can learn a different pattern, even though they all use the same input vectors.
- Concatenation places the messages end to end. The output projection can mix information from all of them. Heads can learn overlapping behaviour and rarely have such simple interpretations.


**Sources**

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3.2.2. Both rows are teaching examples.
- ASTROMER project notebook 04_pretrained_model.ipynb and src/layers/attention.py, HeadAttentionMulti.call.
-->

---
class: astromer-ii enc-app enc-norm
---

<div class="enc-apptag">Appendix 3 of 6</div>

# Where does layer normalisation go?

For a sublayer $F$ and input sequence $X$, the order changes the residual path.

<div class="enc-norms">
<div>

### Post-norm

$$
Y=\mathrm{LN}\big(X+F(X)\big)
$$

Normalise the residual sum.

</div>
<div>

### Pre-norm

$$
Y=X+F\big(\mathrm{LN}(X)\big)
$$

Normalise the input to $F$.

</div>
</div>

### What does layer normalisation compute?

For each token vector $\mathbf x$, compute its mean and variance over the $d$ features.

$$
\mu=\frac1d\sum_{k=1}^d x_k,\qquad
s^2=\frac1d\sum_{k=1}^d(x_k-\mu)^2,\qquad
\mathrm{LN}(\mathbf x)_k=\gamma_k\frac{x_k-\mu}{\sqrt{s^2+\varepsilon}}+\beta_k
$$

We learn **scale** $\gamma_k$ and **offset** $\beta_k$ per feature. $\varepsilon>0$ prevents division by zero.

<!--
**Notes**

- F can be the attention sublayer or the feed-forward network. LN acts on each token independently, even when attention mixes tokens.
- Post-norm is the version in the main chapter. In pre-norm the skip path carries X directly to the next block. A pre-norm stack often includes one final normalisation.
- The scale γ here is local to layer normalisation. It is unrelated to the depth scores in the posterior estimator.


**Sources**

- Ba et al., [Layer Normalization](https://arxiv.org/abs/1607.06450), §3.
- Xiong et al., [On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html), §2.
-->

---
class: astromer-ii enc-app enc-act
---

<div class="enc-apptag">Appendix 4 of 6</div>

# Which activation goes between the linear maps?

The activation makes the network nonlinear. For GELU, $\Phi$ is the standard normal cumulative distribution function.

<div class="enc-acts">
<div>

### ReLU

$\max(0,x)$

</div>
<div>

### GELU

$x\,\Phi(x)$

</div>
<div>

### SiLU

$x/(1+e^{-x})$

</div>
</div>
<svg viewBox="0 0 792 162" width="100%" role="img" aria-label="Three activation functions on the same axes. GELU and SiLU allow small negative outputs.">
  <g v-for="(fn,i) in functions" :key="i" :transform="'translate('+(132+i*264)+',114)'">
    <path d="M-114 0 H114 M0 -106 V26" stroke="#8da5b3" stroke-width="1.2"/>
    <g fill="#425f73" text-anchor="middle">
      <text x="-108" y="43">−3</text><text x="0" y="43">0</text><text x="108" y="43">3</text>
      <text x="-16" y="-86">3</text>
    </g>
    <polyline :points="activationCurve(fn)" fill="none" stroke="#007776" stroke-width="3.2"/>
    <line :x1="36*x" :x2="36*x" y1="0" :y2="-30*fn(x)" stroke="#b74817" stroke-dasharray="3 3"/>
    <circle :cx="36*x" :cy="-30*fn(x)" r="5" fill="#b74817" stroke="white" stroke-width="1.5"/>
  </g>
</svg>
<div class="enc-outputs"><output v-for="fn in functions" :key="fn.name">{{fn(x).toFixed(3).replace('-', '−')}}</output></div>
<label class="enc-slider" @click.stop @keydown.stop @pointerdown.stop @touchstart.stop>
  <span>Input <i>x</i> = {{x.toFixed(1).replace('-', '−')}}</span>
  <input type="range" min="-3" max="3" step="0.1" v-model.number="x" aria-label="Activation input"/>
</label>
<div class="enc-act-note">ReLU sets negative inputs to zero. GELU and SiLU shrink them smoothly.</div>

<script setup>
import {ref} from 'vue'
const x=ref(-1)
// Simpson integration of the standard normal density from 0 to t, for |t| ≤ 3.
function cdf(t) {
  const h=t/48
  let sum=1+Math.exp(-t*t/2)
  for(let i=1;i<48;i++) sum+=(i%2?4:2)*Math.exp(-((i*h)**2)/2)
  return .5+sum*h/(3*Math.sqrt(2*Math.PI))
}
const functions = [function relu(t){return Math.max(0,t)},function gelu(t){return t*cdf(t)},function silu(t){return t/(1+Math.exp(-t))}]
const activationCurve = fn=>Array.from({length:121},(_,j)=>[36*(j/20-3),-30*fn(j/20-3)].join(',')).join(' ')
</script>

<!--
**Notes**

- Move the slider from −1 to zero and then to a positive input. All three plots share the same axis scales. The orange numbers are the activation outputs.
- Φ is the standard normal cumulative distribution function. GELU weights the input by Φ, while SiLU uses the logistic sigmoid. SiLU is also called Swish with parameter one.
- ReLU is piecewise linear with a corner at zero. Both smooth alternatives have a region with a negative slope.


**Sources**

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3.3.
- Hendrycks and Gimpel, [Gaussian Error Linear Units](https://arxiv.org/abs/1606.08415).
- Ramachandran et al., [Searching for Activation Functions](https://arxiv.org/abs/1710.05941).
-->

---
class: astromer-ii enc-app enc-pool
---

<div class="enc-apptag">Appendix 5 of 6</div>

# How do we summarise a sequence?

Suppose the encoder returns $n$ token vectors $\mathbf h_i$, each with $d$ features.

| Method | Output | Size | How tokens contribute |
|---|---|---:|---|
| Mean pooling | $\frac1n\sum_i\mathbf h_i$ | $d$ | Every token contributes equally. |
| Flattening | $[\mathbf h_1^\top,\ldots,\mathbf h_n^\top]^\top$ | $nd$ | Tokens keep their original order. |
| Learned pooling | $\sum_i a_i\mathbf h_i$ | $d$ | The model learns token weights. |

For learned pooling, a network $g$ scores each token. Softmax gives the weights.

$$
a_i=\frac{\exp g(\mathbf h_i)}{\sum_j\exp g(\mathbf h_j)}
$$

**M0 averages token vectors** at each depth, then learns a weighted average of the seven depth summaries. The pooled vector $\mathbf z$ has 256 features.

<!--
**Notes**

- Averaging discards the explicit token axis. The token features themselves can already carry position information. Exclude padding from averages and attention scores.
- Flattening preserves all entries. A fixed-width head then needs a fixed number of slots. A learned weighted average can handle different sequence lengths but still compresses the sequence.
- The example in the table scores individual tokens. M0 learns seven global depth weights, shared by all stars, after taking the mean at each depth. These two operations act on different axes.


**Sources**

- Lin et al., [A Structured Self-Attentive Sentence Embedding](https://arxiv.org/abs/1703.03130), §2, single attention vector. Nie et al., [A Time Series is Worth 64 Words](https://arxiv.org/abs/2211.14730), §3, flattening head.
- ASTROMER project files lightcurve_npe/encoder/extractor.py and lightcurve_npe/posterior/aggregator.py.
-->

---
class: astromer-ii enc-app enc-patches
---

<div class="enc-apptag">Appendix 6 of 6</div>

# How does patching turn samples into tokens?

PatchTST embeds each group of $P$ consecutive samples as one token. With stride $S$, the first sample of patch $j$ has index $a_j=1+(j-1)S$.

$$
\mathbf x_j=(y_{a_j},\ldots,y_{a_j+P-1})^\top,\qquad \mathbf h_j^{(0)}=W_P\mathbf x_j+\mathbf b_P+\mathbf p_j
$$

<svg viewBox="0 0 792 177" class="enc-diagram enc-curve" role="img" aria-label="Six patches of twelve samples each. The last patch has a peak followed by a dip, as does the second patch. The numbers give attention weights over the first five patches.">
  <g v-for="(patch,j) in patches" :key="j" :transform="'translate('+(j*132)+',0)'">
    <rect x="1" y="31" width="130" height="110" :fill="j===5?'#f4eefb':j===1?'#e2f3f0':'#f4f7f9'"/>
    <text v-if="j===5" x="66" y="21" class="enc-query-text">Query <tspan class="enc-vector">q<tspan>6</tspan></tspan></text>
    <g v-else>
      <text x="66" y="21" class="enc-weight-text">{{(100*alpha[j]).toFixed(1)}}%</text>
      <rect x="1" :width="130*alpha[j]" y="28" height="4" fill="#2567a1"/>
    </g>
    <path d="M0 86H132" stroke="#c6d5df" stroke-dasharray="3 3"/>
    <g :style="{color:j===5?'#674196':j===1?'#006e70':'#577084'}">
      <polyline :points="patch.map((y,i)=>[11+10*i,86-30*y].join(',')).join(' ')" fill="none" stroke="currentColor" stroke-width="2.3"/>
      <circle v-for="(y,i) in patch" :key="i" :cx="11+10*i" :cy="86-30*y" r="2.65" fill="currentColor"/>
    </g>
    <text x="66" y="163" class="enc-vector">x<tspan>{{j+1}}</tspan></text>
  </g>
</svg>
<div class="enc-patch-math">

Example with $P=12$, $\mathbf q_6=\mathbf x_6$ and $\mathbf k_j=\mathbf x_j$

$\displaystyle\alpha_{6j}=\operatorname{softmax}_{j<6}\!\left(\frac{\mathbf x_6^\top\mathbf x_j}{\sqrt{12}}\right)$

</div>

<script setup>
const patches=[
  [-.1,-.6,-.8,-.56,-.1,.6,.93,.52,.06,.36,.26,.03],
  [.03,.15,.67,1.52,1.21,.47,-.32,-1.31,-1.06,-.28,.04,.14],
  [.22,.6,.31,-.28,-.04,.21,.54,.98,.64,.08,-.33,-.25],
  [-.32,-.13,.32,.42,.24,-.14,-.72,-.47,.12,.79,1.03,.53],
  [.34,.58,.22,-.38,-.47,-.93,-.72,.12,.34,.42,.21,.01],
  [.04,.23,.71,1.44,1.29,.39,-.38,-1.43,-1.13,-.38,.03,.09]
]
const scores = patches.slice(0,5).map(p=>p.reduce((s,x,k)=>s+x*patches[5][k],0)/Math.sqrt(12))
const denom = scores.reduce((sum,s)=>sum+Math.exp(s),0)
const alpha = scores.map(s=>Math.exp(s)/denom)
</script>

<!--
**Notes**

- A length T series gives floor((T − P)/S) + 1 complete patches without padding. A stride smaller than P creates overlapping patches. The model projects each patch into the hidden space and adds a position vector.
- This example uses six non-overlapping patches, with P = S = 12. Compare the sixth patch with the previous five using their raw sample vectors as the query and keys. The second patch receives approximately 75 percent of the weight.
- The weights come from the synthetic values in the plot. The example excludes self-matches and omits positional signals for the score calculation. A trained model learns its projections and may attend to the query patch itself.


**Sources**

- Nie et al., [A Time Series is Worth 64 Words](https://arxiv.org/abs/2211.14730), §3. Project files models/patchtst/forecaster.py and models/patchtst/backbone.py. The project uses normalised channels and end padding.
-->
