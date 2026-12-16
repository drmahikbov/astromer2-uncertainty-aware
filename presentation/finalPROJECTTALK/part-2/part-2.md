---
theme: default
title: Transformer Encoders for Beginners
colorSchema: light
transition: none
layout: default
class: astromer-ii enc-intro
fonts:
  sans: Inter
  local: [Inter]
---

<div class="enc-intro-copy">
<div class="enc-part">Part II</div>

# Transformer <br>Encoders <br>for Beginners

</div>

<svg viewBox="0 0 980 551" class="enc-layers" :class="{ 'enc-animate': active && !isPrintMode && ['slide', 'presenter'].includes($renderContext) }" role="img" aria-label="A dotted signal passes through three encoder layers. The orange dots track one position as its features change.">
  <g v-once>
    <polyline :points="signal.map(p=>p.join(',')).join(' ')" stroke="#007776" opacity=".3" fill="none"/>
    <circle v-for="([x,y],i) in signal" :key="i" :cx="x" :cy="y" r="3.9" fill="#007776"/>
    <circle :cx="signal[focus][0]" :cy="signal[focus][1]" r="6.5" fill="#c65520" stroke="white" stroke-width="1.8"/>
    <circle :cx="signal[focus][0]" :cy="signal[focus][1]" r="10" stroke="#c65520" stroke-width="1.3" opacity=".72" fill="none"/>
    <g v-for="(layer,k) in layers" :key="k" :style="{'--delay': (0.192 + 0.704*k)+'s'}">
      <g class="enc-traces">
        <path :d="layer.guides" stroke="#007776" opacity=".11"/>
        <path :d="layer.trace" stroke="#c65520" stroke-width="1.75" opacity=".72"/>
      </g>
      <g class="enc-plane">
        <polygon :points="layer.outline" fill="#f2f9f8" fill-opacity=".94" stroke="#7faaa9" stroke-opacity=".3"/>
        <circle v-for="(dot,id) in layer.dots" :key="id" v-bind="dot"/>
        <circle :cx="layer.x" :cy="layer.y" r="6.5" fill="#c65520" stroke="white" stroke-width="1.8"/>
        <circle :cx="layer.x" :cy="layer.y" r="10" stroke="#c65520" stroke-width="1.3" opacity=".72" fill="none"/>
      </g>
    </g>
  </g>
</svg>

<script setup>
import { useIsSlideActive, useNav } from '@slidev/client'
const active = useIsSlideActive()
const { isPrintMode } = useNav()

// Isometric view of 35 positions and 13 illustrative features per position.
const focus = 21
function point(i, j, depth) {
  const a = (i - 17) / 17, b = (j - 6) / 6
  const wave = depth === 0 ? 30 * Math.sin(i * Math.PI / 7) : 0
  return [718 + 167*a - 58*b, 443 - 111*depth + 41*a + 33*b - wave]
}
const signal = Array.from({length:35}, (_,i) => point(i, 6, 0))
const layers = [1,2,3].map(depth => {
  const [x,y] = point(focus, 6, depth)
  const connect = i => 'M' + point(i,6,depth-1) + 'L' + point(i,6,depth)
  const guides = Array.from({length:18}, (_,i) => connect(2*i)).join('')
  const outline = [[0,0],[34,0],[34,12],[0,12]].map(([i,j]) => point(i,j,depth)).join(' ')
  const dots = []
  for (let i=0; i<35; i++) {
    const u = i * .39
    const peak = .56*Math.sin(u + .8*depth) + .16*Math.sin(2.2*u - 1.4*depth)
    for (let j=0; j<13; j++) {
      const [cx,cy] = point(i,j,depth)
      const distance = (j-6)/6 - peak
      const intensity = .1 + .88*Math.exp(-5*distance**2) + .17*Math.cos(i*1.35 + j*.8 + depth)
      const value = Math.min(1, Math.max(.08, intensity))
      const fill = i === focus ? '#c65520' : value > .82 ? '#123b58' : '#007776'
      dots.push({cx, cy, r:1.65 + 1.68*value, fill, opacity:.16 + .82*value})
    }
  }
  return { x, y, guides, trace:connect(focus), outline, dots }
})
</script>

<!--
**Notes**

- What happens inside the encoder that produced the identical summaries we just saw? Start with a simple problem of reference, then return to time series.
- Follow the orange marker through the three layers. Each layer updates the representation of the same position. The signal and features are illustrative.
-->

---
class: astromer-ii enc-why
---

# Why attention?

Self-attention gives each token a representation that depends on its context.

<div class="enc-reference">
<div class="enc-ball" role="img" aria-label="A dachshund has just dropped a purple ball."><sup>1</sup></div>
<div class="enc-pronouns">
<div v-if="$clicks===0" class="enc-open">The dog dropped the ball. <b>It</b> …</div>
<div v-click="1">
<div>The dog dropped the <b>ball</b>. <b>It</b> bounced.</div>
<div>The <b class="enc-brown">dog</b> dropped the ball. <b class="enc-brown">It</b> barked.</div>
</div>
</div>
</div>

<div v-click="2">
<div class="enc-pair">
<div>
  <div class="enc-scene" role="img" aria-label="A dachshund races after a tabby cat."></div>
  <div>The dog <b>chased</b> the cat.</div>
</div>
<div>
  <div class="enc-scene" role="img" aria-label="The tabby chases a startled dachshund."></div>
  <div>The cat <b>chased</b> the dog.</div>
</div>
</div>
<div class="enc-equiv">

Without positional information, unmasked self-attention is **permutation equivariant**.

$$
\operatorname{SA}(HP)=\operatorname{SA}(H)P,\qquad
H=[\mathbf h_1,\ldots,\mathbf h_n],\quad P\;\ldots\;\text{permutation matrix}
$$

</div>
</div>

<div class="enc-credit"><sup>1</sup> Cartoon style inspired by <a href="https://www.gettyimages.ch/detail/illustration/dog-chasing-a-cat-lizenfreie-illustration/1409678456" target="_blank" rel="noopener noreferrer" @click.stop>“Dog Chasing a Cat” by kbeis, Getty Images</a>.</div>

<!--
**Notes** · 30 seconds

- The dog dropped the ball. What does “it” refer to?
- [click] “Bounced” suggests the ball. “Barked” points to the dog. A transformer encoder can use the surrounding words to represent the pronoun.
- [click] Now swap the two nouns. The verb stays in place. Without position information, its output stays identical, even though the chase reverses. Position or time encodings give the encoder a way to distinguish these sequences.


**Sources**

- Yun et al., [Are Transformers universal approximators of sequence-to-sequence functions?](https://arxiv.org/abs/1912.10077), §2. Hidden states are columns. The identity assumes full attention, shared projections and no position-dependent bias.
- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), §§3.2 and 3.5.
- Original dachshund cartoons generated with OpenAI ImageGen. Style reference by kbeis, [Dog Chasing a Cat](https://www.gettyimages.ch/detail/illustration/dog-chasing-a-cat-lizenfreie-illustration/1409678456), Getty Images, illustration 1409678456.
-->


---
class: astromer-ii enc-attn
---

# The Attention Mechanism

<div class="enc-map">
<div>
<svg viewBox="0 0 390 365" class="enc-diagram" role="img" aria-label="Query q3 from chased matches the five token keys. The value for dog receives 60 percent of the weight and cat receives 24 percent. The values combine into message o3.">
  <rect x="78" y="1" width="234" height="43" rx="6" class="enc-purple"/>
  <text x="195" y="28" class="enc-query-text">Query <tspan class="enc-vector">q<tspan>3</tspan></tspan> from “chased”</text>
  <path d="M195 44V61 M39 61H351" class="enc-branch"/>
  <g v-for="(word,j) in words" :key="j" :transform="'translate('+(39+j*78)+',0)'">
    <path d="M0 61V79" class="enc-branch"/>
    <rect x="-35" y="79" width="70" height="69" rx="5" class="enc-orange"/>
    <text y="100" font-weight="600">{{word}}</text>
    <text y="121" class="enc-vector">h<tspan>{{j+1}}</tspan></text>
    <text y="141" class="enc-key-text enc-vector">k<tspan>{{j+1}}</tspan></text>
    <path d="M0 148V164" class="enc-wire" v-click="1"/>
    <g v-click="1">
      <text y="183" class="enc-weight-text">{{ Math.round(100*alpha[j]) }}%</text>
      <rect x="-30" y="194" width="60" height="5" rx="2" fill="#dae4ed"/>
      <rect x="-30" y="194" :width="60*alpha[j]" height="5" rx="2" fill="#2567a1"/>
    </g>
    <g v-click="2">
      <path d="M0 207V220" class="enc-wire"/>
      <rect x="-35" y="220" width="70" height="39" rx="5" class="enc-teal"/>
      <text y="245" class="enc-value-text enc-vector">v<tspan>{{j+1}}</tspan></text>
      <path :d="'M0 259 C0 297 '+(156-j*78)+' 286 '+(156-j*78)+' 319'" stroke="#007776" fill="none" :stroke-width="alpha[j]*17" opacity=".87"/>
    </g>
  </g>
  <g v-click="2">
    <rect x="76" y="318" width="238" height="43" rx="6" class="enc-teal"/>
    <text x="195" y="345" class="enc-value-text">Attention message <tspan class="enc-vector">o<tspan>3</tspan></tspan></text>
  </g>
</svg>
<div class="enc-small" v-click="1">Illustrative attention weights for token 3</div>
</div>
<div class="enc-equations">
<div>
<div class="enc-label">Learned projections</div>

$$
\underbrace{\color{#674196}\mathbf q_i=W_Q\mathbf h_i}_{\text{query}}
\quad\underbrace{\color{#a54a16}\mathbf k_j=W_K\mathbf h_j}_{\text{key}}
\quad\underbrace{\color{#006e70}\mathbf v_j=W_V\mathbf h_j}_{\text{value}}
$$

<div class="enc-dimensions">

$\mathbf h_i,\mathbf h_j\in\mathbb R^d,\quad \mathbf q_i,\mathbf k_j\in\mathbb R^{d_k},\quad \mathbf v_j\in\mathbb R^{d_v}$

</div>
</div>
<div v-click="1">
<div class="enc-label">Scaled scores and softmax weights</div>

$$
s_{ij}=\frac{\mathbf q_i^\top\mathbf k_j}{\sqrt{d_k}},\qquad
{\color{#2567a1}\alpha_{ij}}=\frac{e^{s_{ij}}}{\sum_{r=1}^n e^{s_{ir}}}
$$

</div>
<div v-click="2">
<div class="enc-label">Attention message</div>

$$
{\color{#006e70}\mathbf o_i}=\sum_{j=1}^{n}{\color{#2567a1}\alpha_{ij}}\,{\color{#006e70}\mathbf v_j},
\qquad\sum_{j=1}^n\alpha_{ij}=1
$$

</div>
</div>
</div>

<script setup>
const words = ['The','dog','chased','the','cat']
const alpha = [.04,.60,.08,.04,.24]
</script>

<!--
**Notes** · 45 seconds

- Each token has a hidden representation h. The same three learned matrices project every hidden state into a query, a key and a value. The left side fixes the query at position three. “Who performed the action?” is an analogy for this particular query.
- [click] For any position i, compare its query with the key at each position j. Scale by the square root of the key dimension. Softmax converts those scores into weights across the sequence. In this illustration the dog gets the largest weight, followed by the cat.
- [click] The paths show how strongly each value contributes to the message at position three. Every query receives its own weighted sum.


**Sources**

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3.2.1. The vectors are columns. Only the diagram uses illustrative weights.
-->

---
class: astromer-ii enc-block
---

# From Attention to Transformers

<div class="enc-architecture">
<svg viewBox="0 0 350 406" class="enc-diagram" role="img" aria-label="The five token embeddings pass through L post-norm blocks. Two skip paths bypass attention and the feed-forward network. Each token has one output vector.">
  <g v-for="(word,i) in ['The','dog','chased','the','cat']" :key="word" :transform="'translate('+(35+70*i)+',0)'">
    <rect x="-32" y="1" width="64" height="29" rx="4" class="enc-grey"/>
    <text y="21" class="enc-block-token" font-weight="600">{{word}}</text>
    <path d="M0 30V38" class="enc-wire"/>
  </g>
  <path d="M35 38H315 M175 38V48" class="enc-wire"/>
  <rect x="42" y="48" width="266" height="36" rx="5" class="enc-blue"/>
  <text x="175" y="72" font-weight="600">Embedding + position</text>
  <g v-click="1">
    <rect x="4" y="100" width="342" height="242" rx="9" fill="none" stroke="#8aa3b3" stroke-dasharray="5 4"/>
    <rect x="14" y="90" width="132" height="19" fill="white"/>
    <text x="80" y="105" class="enc-caption-text">Encoder block</text>
    <path d="M175 84V126 M175 164V181" class="enc-wire"/>
    <path d="M175 115H23 V197 H45 M39 193L45 197L39 201" class="enc-skip"/>
    <circle cx="175" cy="115" r="2.4" fill="#466679"/>
    <rect x="46" y="126" width="258" height="38" rx="5" class="enc-teal"/>
    <text x="175" y="151" class="enc-value-text">Self-attention</text>
    <rect x="46" y="181" width="258" height="33" rx="5" class="enc-grey"/>
    <text x="175" y="203">Residual sum + layer norm</text>
  </g>
  <g v-click="2">
    <path d="M175 214V237 M175 275V292" class="enc-wire"/>
    <path d="M175 225H23 V308 H45 M39 304L45 308L39 312" class="enc-skip"/>
    <circle cx="175" cy="225" r="2.4" fill="#466679"/>
    <rect x="46" y="237" width="258" height="38" rx="5" class="enc-purple"/>
    <text x="175" y="262" class="enc-query-text">Feed-forward network</text>
    <rect x="46" y="292" width="258" height="33" rx="5" class="enc-grey"/>
    <text x="175" y="314">Residual sum + layer norm</text>
  </g>
  <g v-click="3">
    <path d="M175 325V355 M35 355H315" class="enc-wire"/>
    <path d="M175 333H325V115H180" class="enc-skip" stroke-dasharray="5 3"/>
    <path d="M186 111L179 115L186 119" class="enc-skip"/>
    <rect x="304" y="210" width="40" height="25" fill="white"/>
    <text x="324" y="228" class="emath">× L</text>
    <g v-for="i in 5" :key="i" :transform="'translate('+(i*70-35)+',0)'">
      <path d="M0 355 V364" class="enc-wire"/>
      <rect v-for="j in 6" :key="j" :x="(j-3.5)*8-3.3" y="364" width="6.6" height="17" rx="1.2" fill="#007776" :opacity="0.32+0.12*((i*3+j*5)%6)"/>
    </g>
    <text x="175" y="402" class="enc-value-text">Contextual representations</text>
  </g>
</svg>
<div class="enc-algebra">
<div class="enc-input">

$\mathbf h_i^{(0)}=E(x_i)+\mathbf p_i$

</div>
<div v-click="1">

$\mathbf o_i^{(\ell)}=\sum_j\alpha_{ij}^{(\ell)}\mathbf v_j^{(\ell)}$

</div>
<div v-click="1">

$\tilde{\mathbf h}_i^{(\ell)}=\mathrm{LN}_1\!\left(\mathbf h_i^{(\ell)}+W_O\mathbf o_i^{(\ell)}\right)$

</div>
<div v-click="2">

$\mathrm{FFN}(\mathbf h)=W_2\,\sigma(W_1\mathbf h+\mathbf b_1)+\mathbf b_2$

</div>
<div v-click="2">

$\mathbf h_i^{(\ell+1)}=\mathrm{LN}_2\!\left(\tilde{\mathbf h}_i^{(\ell)}+\mathrm{FFN}\bigl(\tilde{\mathbf h}_i^{(\ell)}\bigr)\right)$

</div>
<div v-click="3">

$H^{(L)}=[\mathbf h_1^{(L)},\ldots,\mathbf h_5^{(L)}]\in\mathbb R^{d\times5}$

</div>
</div>
</div>

<!--
**Notes** · 45 seconds

- Start with a token embedding and add the position vector. Inside a block, the superscript ℓ gives the input depth, starting at zero.
- [click] Every position receives an attention message. The output projection maps it to the residual width d. Trace the upper skip path. We add the block input and normalise across features. The tilde marks this intermediate hidden state.
- [click] The feed-forward network acts independently on each token. Two affine maps surround the nonlinearity σ. A second residual connection and layer normalisation complete the block.
- [click] Each of the L blocks has its own parameters. Five tokens still give five vectors, now with contextual information.


**Sources**

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), §§3.1–3.5. This simplified post-norm block omits dropout and suppresses layer indices on the learned matrices and biases. The output shading is schematic.
-->

---
class: astromer-ii enc-series
---

# Beyond Language: Time-Series Representation Learning

Which other positions provide context for the current token?

<div class="enc-domain-pair">
<div class="enc-language">
<div class="enc-label">Language</div>
<svg viewBox="0 0 610 128" class="enc-diagram" role="img" aria-label="The verb chased is the query. The word dog is a relevant source token.">
  <g v-for="(word,j) in ['The','dog','chased','the','cat']" :key="word" :transform="'translate('+(61+122*j)+',0)'">
    <text y="98" :class="j===2?'enc-query-text':j===1?'enc-match-text':''">{{word}}</text>
    <path v-if="j===1 || j===2" d="M-48 110H48" :stroke="j===1?'#a54a16':'#674196'" stroke-width="2.6"/>
  </g>
  <path d="M305 69C305 5 183 5 183 69 M176 61L183 69L190 61" class="enc-link"/>
  <text x="334" y="45" class="enc-query-text enc-vector">q<tspan>i</tspan></text>
  <text x="155" y="45" class="enc-match-text enc-vector">k<tspan>j</tspan></text>
</svg>
</div>
<div class="enc-measurements" v-click="1">
<div class="enc-label">Time series</div>
<svg viewBox="0 0 610 177" class="enc-diagram" role="img" aria-label="Two similar peaks in a time series. A later measurement queries an earlier measurement with a similar local context.">
  <path d="M12 151H600L592 147M600 151L592 155" class="enc-wire"/>
  <text x="305" y="175" class="enc-axis">Time</text>
  <polyline :points="points.map(([x,y])=>x+','+y).join(' ')" fill="none" stroke="#849eae" stroke-width="2"/>
  <circle v-for="([x,y],j) in points" :key="j" :cx="x" :cy="y" :r="j===13 || j===53 ? 6.4 : 3.2" :fill="j===53?'#674196':j===13?'#a54a16':'#58758a'" stroke="white" stroke-width="1"/>
  <path d="M489 54C453 -3 188 -3 129 54 M129 43V54L140 52" class="enc-link"/>
  <text x="513" y="44" class="enc-query-text enc-vector">q<tspan>i</tspan></text>
  <text x="104" y="44" class="enc-match-text enc-vector">k<tspan>j</tspan></text>
</svg>
</div>
</div>

<script setup>
const points=Array.from({length:66},(_,j)=>{
  const peak = Math.min(Math.abs(j-13),Math.abs(j-53))
  const value = peak<6 ? [0,11,34,52,65,59][peak] : 43+11*Math.sin(j*.62)+7*Math.cos(j*.96)
  return [12+9*j,65+value+2*Math.cos(2*j)]
})
</script>

<!--
**Notes** · 15 seconds

- Which other positions provide context? For “chased”, the query can pick up the subject, “dog”.
- [click] For a measurement near a peak, the same operation can retrieve an earlier observation with a similar local pattern. Here each token represents one measurement.


**Sources**

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3.2. The synthetic series illustrates a possible learned relationship. At deeper layers the hidden state at a single time can already represent its neighbourhood.
-->


---
class: astromer-ii enc-learn
---

# How Transformers Learn

<div class="enc-legend"><i></i>Observed<i></i>Target<i></i>Prediction</div>
<div class="enc-objectives">
<div v-for="(task,r) in tasks" :key="task.title" class="enc-task" :class="{'enc-show':r===0 || $clicks>=1}">
  <div class="enc-label">{{task.title}}</div>
  <div class="enc-sub">{{task.subtitle}}</div>
  <svg viewBox="0 0 374 206" class="enc-diagram" role="img" :aria-label="task.alt">
    <g v-for="(start,i) in task.gaps" :key="i">
      <rect :x="coord(start-.5,r)" y="4" :width="coord(start+5.5,r)-coord(start-.5,r)" height="47" rx="3" fill="#edf1f5" stroke="#8296a7" stroke-dasharray="4 3"/>
      <text :x="coord(start+2.5,r)" y="33" class="enc-mask">ℳ</text>
    </g>
    <path v-for="(section,i) in task.visible" :key="i" :d="curve(section,r,27)" stroke="#58758a" stroke-width="2.7" fill="none"/>
    <g v-if="r===1">
      <path :d="'M'+coord(47.5,r)+' 4v47'" stroke="#8ca4b4" stroke-dasharray="3 3"/>
      <text x="316" y="33" fill="#64798a" class="emath">H</text>
      <path d="M268 26h32 M268 26l5 -3 M268 26l5 3 M331 26h33 M364 26l-5 -3 M364 26l-5 3" class="enc-wire"/>
    </g>
    <path d="M187 53V65 M187 94V105 M187 134V148" class="enc-wire"/>
    <rect x="40" y="64" width="294" height="31" rx="5" class="enc-teal"/>
    <text x="187" y="85" class="enc-value-text">Transformer encoder <tspan class="emath">E<tspan dy="4" style="font-size:15px">θ</tspan></tspan></text>
    <rect x="40" y="105" width="294" height="30" rx="5" class="enc-purple"/>
    <text x="187" y="126" class="enc-query-text">{{task.head}} head <tspan class="emath">g<tspan dy="4" style="font-size:15px">φ</tspan></tspan></text>
    <g v-for="(range,i) in task.targets" :key="i">
      <rect :x="coord(range[0]-.5,r)" y="149" :width="coord(range[1]+.5,r)-coord(range[0]-.5,r)" height="50" fill="#fff2e7"/>
      <path :d="'M'+coord(range[0]-.5,r)+' 149v50'+(r===0?' M'+coord(range[1]+.5,r)+' 149v50':'')" stroke="#ba6b36" stroke-dasharray="3 3" fill="none"/>
    </g>
    <path :d="curve([0,task.end],r,174)" fill="none" stroke="#58758a" stroke-width="2.3"/>
    <g v-for="(range,i) in task.targets" :key="i">
      <path :d="curve(range,r,174)" fill="none" stroke="#2567a1" stroke-width="2.5"/>
      <path :d="curve(range,r,174,true)" fill="none" stroke="#bc4b12" stroke-dasharray="5 4" stroke-width="2.8" stroke-linecap="round"/>
    </g>
  </svg>
</div>
</div>

<div class="enc-mse">
<div>

$\mathcal M\subseteq\{1,\ldots,T\}$, masked indices

$$
\mathcal L_{\rm rec}=\frac{1}{|\mathcal M|}\sum_{i\in\mathcal M}(\hat y_i-y_i)^2
$$

</div>
<div v-click="1">

$\mathbf y_{1:T}$ observed, $H$ forecast steps

$$
\mathcal L_{\rm pred}=\frac1H\sum_{h=1}^{H}(\hat y_{T+h}-y_{T+h})^2
$$

</div>
</div>

<script setup>
const tasks=[
  {title:'Masked reconstruction',subtitle:'Self-supervised learning',head:'Reconstruction',
   gaps:[8,21], visible:[[0,7.5],[13.5,20.5],[26.5,47]],targets:[[8,13],[21,26]],end:47,
   alt:'Two masked intervals in a time series. The reconstruction head predicts the withheld values inside those intervals.'},
  {title:'End-to-end forecasting',subtitle:'Task-specific learning',head:'Forecasting',
   gaps:[],visible:[[0,47]],targets:[[48,67]],end:67,
   alt:'The encoder sees the observed history. The forecasting head predicts the next twenty measurements.'}
]
const coord=(i,r)=>6+i*362/tasks[r].end
const signal=t=>16*Math.sin(.32*t+.1)+4*Math.sin(.59*t+.5)
const curve=([a,b],r,base,pred=false)=>Array.from({length:4*(b-a)+1},(_,k)=>{
  const t=a+k/4
  const value=pred ? .82*signal(t+.94)+2.3*Math.cos(.43*t):signal(t)
  return (k?'L':'M')+coord(t,r).toFixed(2)+' '+(base-value).toFixed(2)
}).join(' ')
</script>

<!--
**Notes** · 25 seconds

- Mask the measurements indexed by M. The reconstruction loss compares the dashed estimates with the true values only inside those gaps.
- [click] For forecasting, the input is the observed history until T. The loss covers the next H measurements.
- For the posterior experiment we then freeze the encoder and reuse its features.


**Sources**

- Project examples in docs/noisy-sine-forecasting.md and experiments/patchtst/run.py. The single-channel squared losses illustrate the two tasks. The curves are synthetic and illustrate model outputs.
- ASTROMER notebooks 04 and 10. The diagram describes the intended masking objective. The later masking experiment tests whether M0 actually hid its targets. The reconstruction scores later in the deck use RMSE.
- The encoder parameters are θ and the head parameters are φ. The next section uses θ for the simulator coefficients.
-->

---
layout: default
class: a3 task-comparison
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
.a3.task-comparison table { margin: 20px 0; }
.a3.task-comparison td { width: 36%; }
.a3.task-comparison td:first-child { width: 28%; font-weight: 600; }
</style>

<!--
**Notes**

- We just saw how the encoder learns to reconstruct hidden measurements. If we train it for longer, will the posterior necessarily improve?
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

<div class="intervals posterior-plot">
<svg viewBox="0 0 860 220" width="100%" role="img" aria-label="Two illustrative 90 percent credible intervals for a, both centred on 0.4. The narrow interval goes from 0.2 to 0.6. The wide one goes from minus 0.4 to 1.2.">
  <g v-for="tick in [-0.4,0,0.4,0.8,1.2]" :key="tick">
    <line :x1="516+360*(tick-0.4)" y1="28" :x2="516+360*(tick-0.4)" y2="153" stroke="#d7e2e9" />
    <text :x="516+360*(tick-0.4)" y="178" text-anchor="middle" style="font-size:17px !important" fill="#39576e">{{ tick.toFixed(1).replace('-', '−') }}</text>
  </g>
  <g v-for="row in [{y:58,d:0.2,name:'Narrow posterior',c:'#007776'},{y:124,d:0.8,name:'Wide posterior',c:'#b74817'}]" :key="row.name" :transform="'translate(0,'+row.y+')'">
    <text x="0" y="6" :fill="row.c" style="font-size:19px !important" font-weight="600">{{ row.name }}</text>
    <line :x1="516-360*row.d" :x2="516+360*row.d" y1="0" y2="0" :stroke="row.c" stroke-width="6"/>
    <line v-for="side in [-1,1]" :key="side" :x1="516+side*360*row.d" :x2="516+side*360*row.d" y1="-11" y2="11" :stroke="row.c" stroke-width="3"/>
    <circle cx="516" cy="0" r="9" :fill="row.c" stroke="white" stroke-width="2"/>
  </g>
  <text x="516" y="16" style="font-size:17px !important" font-weight="600" fill="#123b58" text-anchor="middle">Mean = 0.4</text>
  <text x="516" y="210" style="font-size:17px !important" text-anchor="middle" fill="#39576e">Sine coefficient <tspan font-family="KaTeX_Math" font-style="italic">a</tspan></text>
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
