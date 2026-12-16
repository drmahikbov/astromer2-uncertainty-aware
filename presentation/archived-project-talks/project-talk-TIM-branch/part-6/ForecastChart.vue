<script setup>
import data from './figures/sine.json'

defineProps({ kind: {type: String, required: true} })
const {variance, sweep, candidates, tracking, risk} = data
const series = {
  standard:        {label:'Standard',             color:'#334b60', dash:'9 5', symbol:'M-3.6,0a3.6,3.6 0 1,0 7.2,0a3.6,3.6 0 1,0 -7.2,0'},
  oracle_input:    {label:'Exact-mean input', color:'#007773', dash:'2 5', symbol:'M-3.5,-3.5h7v7h-7Z'},
  oracle_uaa:      {label:'Oracle UAA',           color:'#b64d12', symbol:'M0,-4.6 4.5,3.4 -4.5,3.4Z'},
  sample_input:    {label:'Sample-mean input',          color:'#724699', symbol:'M-3.5,0a3.5,3.5 0 1,0 7,0a3.5,3.5 0 1,0 -7,0'},
  conditional_uaa: {label:'Conditional UAA',      color:'#007773', symbol:'M-3.4,-3.4h6.8v6.8h-6.8Z', k:16},
  auxiliary_uaa:   {label:'Auxiliary UAA',        color:'#864c90', symbol:'M0,-4.4 4.4,0 0,4.4 -4.4,0Z', k:4},
}
const varianceTicks = [0,.2,.4,.6,.8,1]
const points = (x,y) => x.map((a,i)=>[a,y[i]].join(',')).join(' ')
const band = (x,lo,hi) => points([...x,...x.slice().reverse()],[...lo,...hi.slice().reverse()])
const noiseX = v => 68+318*v
const drawsX = k => 491+62*Math.log2(k/4)
const logAxis = (min,max) => v=>221-185*Math.log(v/min)/Math.log(max/min)
const comparisons = [
  {x:variance.map(noiseX), y:logAxis(.00021,.18), left:68, right:386,
   xs:varianceTicks.map(v=>[noiseX(v),v]), label:'Noise variance σ²',
   ticks:[[.1,'10⁻¹'],[.01,'10⁻²'],[.001,'10⁻³']], minor:[.0005,.002,.005,.02,.05],
   lines:{standard:sweep.standard,oracle_uaa:sweep.oracle_uaa}},
  {x:candidates.k.map(drawsX), y:logAxis(.006,.17), left:491, right:801,
   xs:candidates.k.map(k=>[drawsX(k),k]), label:'Posterior draws K  (σ² = 1)',
   ticks:[[.1,'10⁻¹'],[.01,'10⁻²']], minor:[.02,.05],
   lines:{sample_input:candidates.sample_input,oracle_uaa:candidates.oracle_uaa}},
]
const legend = [['standard',12],['oracle_uaa',190],['sample_input',383],['oracle_input',618]]
const epochX = e => 45+16.75*e
const tx = tracking.epoch.map(epochX)
const diagnostics = [
  {title:'Wasserstein distance W₂', color:'#007773', y:d=>152-7.1*d, ticks:[0,4,8,12,16], values:tracking.distance},
  {title:'Validation excess MSE', color:'#b64d12', y:v=>152-142*v, ticks:[0,.2,.4,.6,.8], values:tracking.excess},
]
const riskX = v => 75+531*v
const riskY = v => 239-1740*v
const rx = variance.map(riskX)
const adjust = {standard:0, conditional_uaa:-5, auxiliary_uaa:6, oracle_uaa:-1}
</script>

<template>
  <svg v-if="kind==='benchmark'" class="data-plot" viewBox="0 0 816 273" role="img" aria-label="Logarithmic excess risk. Left, Standard and Oracle UAA versus noise variance. Right, at variance one, both sample-mean input and Oracle UAA improve with more posterior draws. The horizontal references are Standard and the exact posterior mean.">
    <g v-for="[key,offset] in legend" :key="key" :transform="'translate('+offset+' 13)'">
      <path d="M0 0h33" :stroke="series[key].color" stroke-width="2.8" stroke-linecap="round" :stroke-dasharray="series[key].dash"/>
      <path v-if="!series[key].dash" :d="series[key].symbol" transform="translate(16.5,0)" fill="white" :stroke="series[key].color" stroke-width="2"/>
      <text x="42" y="6" style="font-size:17px;font-weight:600" :fill="series[key].color">{{series[key].label}}</text>
    </g>
    <text class="axis" transform="translate(14,129) rotate(-90)">Excess risk</text>
    <g v-for="(panel,j) in comparisons" :key="j">
      <line v-for="v in panel.minor" :key="v" :x1="panel.left" :x2="panel.right" :y1="panel.y(v)" :y2="panel.y(v)" stroke="#ecf0f3"/>
      <g v-for="[n,label] in panel.ticks" :key="n">
        <line :x1="panel.left" :x2="panel.right" :y1="panel.y(n)" :y2="panel.y(n)" class="gridline"/>
        <text :x="panel.left-9" :y="panel.y(n)+6" text-anchor="end" style="font-size:17px">{{label}}</text>
      </g>
      <path :d="'M'+panel.left+' 35 V221 H'+panel.right" class="baseline" fill="none"/>
      <template v-if="j===1">
        <line v-for="key in ['standard','oracle_input']" :key="key" :x1="panel.left" :x2="panel.right" :y1="panel.y(candidates[key])" :y2="panel.y(candidates[key])" :stroke="series[key].color" :stroke-dasharray="series[key].dash" stroke-linecap="round" stroke-width="2.7"/>
      </template>
      <g v-for="(r,key) in panel.lines" :key="key">
        <polygon :points="band(panel.x,r.low.map(panel.y),r.high.map(panel.y))" :fill="series[key].color" opacity=".14"/>
        <polyline :points="points(panel.x,r.mean.map(panel.y))" :stroke="series[key].color" :stroke-dasharray="series[key].dash" stroke-width="2.8"/>
        <path v-for="(m,i) in r.mean" :key="i" :d="series[key].symbol" :transform="'translate('+panel.x[i]+','+panel.y(m)+')'" fill="white" :stroke="series[key].color" stroke-width="1.9"/>
      </g>
      <text v-for="[x,label] in panel.xs" :key="x" :x="x" y="242" text-anchor="middle">{{label}}</text>
      <text :x="(panel.left+panel.right)/2" y="267" class="axis">{{panel.label}}</text>
    </g>
  </svg>

  <svg v-else-if="kind==='tracking'" class="data-plot" viewBox="0 0 816 207" role="img" aria-label="Over 20 epochs the median Wasserstein distance increases from 3.75 to 13.07, while validation excess MSE falls from 0.636 to 0.056. Bands show the interquartile range.">
    <g v-for="({title,color,y,ticks,values},j) in diagnostics" :key="j" :transform="'translate('+(j*421)+' 0)'">
      <text :fill="color" x="212" y="18" text-anchor="middle" style="font-size:18px;font-weight:600">{{title}}</text>
      <g v-for="tick in ticks" :key="tick">
        <line x1="45" x2="380" :y1="y(tick)" :y2="y(tick)" :class="tick?'gridline':'baseline'"/>
        <text x="35" :y="y(tick)+5" text-anchor="end">{{tick}}</text>
      </g>
      <polygon :points="band(tx,values.low.map(y),values.high.map(y))" :fill="color" opacity=".16"/>
      <polyline :points="points(tx,values.median.map(y))" :stroke="color" stroke-width="3"/>
      <circle v-for="(v,i) in values.median" :key="i" :cx="tx[i]" :cy="y(v)" r="4" fill="white" :stroke="color" stroke-width="2.3"/>
      <text v-for="e in [0,5,10,15,20]" :key="e" :x="epochX(e)" y="171" text-anchor="middle">{{ e }}</text>
    </g>
    <text class="axis" x="408" y="196">Training epoch · median and interquartile range across Conditional UAA runs</text>
  </svg>

  <svg v-else-if="kind==='risk'" class="data-plot" viewBox="0 0 816 285" role="img" aria-label="Excess test MSE above Bayes risk, with pointwise 90 percent confidence intervals. At positive variance Oracle UAA has the smallest gap, followed by Auxiliary UAA, Conditional UAA and Standard.">
    <g v-for="v in [0,.03,.06,.09,.12]" :key="v">
      <line x1="75" x2="606" :y1="riskY(v)" :y2="riskY(v)" :class="v?'gridline':'baseline'"/>
      <text x="64" :y="riskY(v)+5" text-anchor="end">{{v?v.toFixed(2):0}}</text>
    </g>
    <text class="axis" transform="translate(17,125) rotate(-90)">Excess risk</text>
    <g v-for="(r,key) in risk" :key="key">
      <polygon :points="band(rx,r.low.map(riskY),r.high.map(riskY))" :fill="series[key].color" opacity=".16"/>
      <polyline :points="points(rx,r.mean.map(riskY))" :stroke="series[key].color" stroke-width="2.9"/>
      <path v-for="(m,i) in r.mean" :key="i" :d="series[key].symbol" :transform="'translate('+rx[i]+','+riskY(m)+')'" fill="white" :stroke="series[key].color" stroke-width="1.8"/>
      <path :d="'M585 '+riskY(r.mean.at(-1))+' l29 '+adjust[key]" :stroke="series[key].color" stroke-width="1.3"/>
      <text x="621" :y="riskY(r.mean.at(-1))+adjust[key]+5" :fill="series[key].color" style="font-weight:600">{{series[key].label}}<tspan v-if="series[key].k" style="font:italic 16px KaTeX_Main,serif">, K = {{series[key].k}}</tspan></text>
    </g>
    <text v-for="v in varianceTicks" :key="v" :x="riskX(v)" y="260" text-anchor="middle">{{v}}</text>
    <text class="axis" x="340" y="283">Noise variance σ²</text>
  </svg>
</template>

<style scoped>
svg.data-plot {overflow:visible}
.data-plot text {font-size:16px;font-variant-numeric:tabular-nums}
.data-plot polyline {fill:none;stroke-linejoin:round;stroke-linecap:round}
.data-plot .gridline {stroke:#d3dfe5;stroke-width:1}
.data-plot .baseline {stroke:#8ca5b3;stroke-width:1.3}
.data-plot text.axis {font-size:17px;font-weight:500;text-anchor:middle}
</style>
