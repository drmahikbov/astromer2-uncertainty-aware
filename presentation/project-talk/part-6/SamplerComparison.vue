<script setup>
import data from './figures/sampler.json'

const steps = [
  {label:'Initial', title:'Histories at initialisation', sample:data.initial, y:109, scale:24, step:1},
  {label:'Trained', title:'Histories at epoch 11', sample:data.trained, y:286, scale:6.6, step:4}
]
const forecast = [
  {label:'Bayes', values:data.bayes, colour:'#007572', marker:'M-3.6 0a3.6 3.6 0 1 0 7.2 0a3.6 3.6 0 1 0 -7.2 0',x:548},
  {label:'Initial', values:data.initial.prediction, colour:'#745097', marker:'M-3.4 -3.4h6.8v6.8h-6.8Z',x:636},
  {label:'Trained', values:data.trained.prediction, colour:'#bd4c13', marker:'M0 -4.6 4.6 0 0 4.6 -4.6 0Z',x:716}
]
const timeX = t=>46+154*t
const leadX = i=>577+37.5*i
const forecastY = v=>109-48*v
const history = (values,scale)=>values.map((v,i)=>[timeX(data.time[i]),-v*scale].join(','))
const interval = scale=>[...history(data.low,scale),...history(data.high,scale).reverse()].join(' ')
const barScale = 159 / Math.max(...steps.map(s=>s.sample.cost))
</script>

<template>
  <svg class="sampler-plot" viewBox="0 0 816 385" role="img" aria-label="Observed histories, posterior and sampler before training and at epoch 11, seven-step forecasts and squared Wasserstein distances. The forecast moves closer to Bayes while the squared distance grows from 12.7 to 172.9.">
    <g class="key" transform="translate(0 40)">
      <circle cx="6" r="3.6" fill="#123b58"/><text x="16" y="5">Observed</text>
      <path d="M102 0h20" stroke="#007572" stroke-width="3"/><text x="128" y="5">Posterior mean</text>
      <rect x="244" y="-6" width="18" height="12" fill="#b8dfda"/><text x="268" y="5">90% interval</text>
      <path d="M366 0h20" stroke="#bd4c13" stroke-width="3"/><text x="392" y="5">Sampler mean</text>
    </g>
    <g v-for="({title,sample,y,scale,step},i) in steps" :key="title">
      <text class="heading" x="1" :y="i?210:16">{{title}}</text>
      <g :transform="'translate(0 '+y+')'">
        <g v-for="tick in [-2,-1,0,1,2]" :key="tick">
          <line class="gridline" x1="42" x2="497" :y1="-tick*step*scale" :y2="-tick*step*scale"/>
          <text x="33" :y="5-tick*step*scale" text-anchor="end">{{tick*step}}</text>
        </g>
        <polygon :points="interval(scale)" fill="#b8dfda"/>
        <polyline v-for="(c,k) in sample.candidates" :key="k" :points="history(c,scale).join(' ')" stroke="#bd4c13" :opacity=".1+2.7*sample.weights[k]" stroke-width="1.1"/>
        <polyline :points="history(sample.mean,scale).join(' ')" stroke="#bd4c13" stroke-width="2.6"/>
        <polyline :points="history(data.posterior,scale).join(' ')" stroke="#007572" stroke-width="2.8"/>
        <circle v-for="(v,j) in data.observed" :key="j" :cx="timeX(data.time[j])" :cy="-v*scale" r="3.3" stroke="white" stroke-width="1" fill="#123b58"/>
        <text v-for="t in [0,.5,1,1.5,2,2.5,2.9]" :key="t" :x="timeX(t)" :y="i?75:69" text-anchor="middle">{{t}}</text>
      </g>
    </g>
    <text x="270" y="383" text-anchor="middle">Time (s)</text>

    <text class="heading" x="541" y="16">Seven-step forecast</text>
    <g v-for="tick in [-1,-.5,0,.5,1]" :key="tick">
      <line class="gridline" x1="571" x2="808" :y1="forecastY(tick)" :y2="forecastY(tick)"/>
      <text x="564" :y="forecastY(tick)+5" text-anchor="end">{{tick}}</text>
    </g>
    <g v-for="series in forecast" :key="series.label">
      <g :transform="'translate('+series.x+' 40)'" class="key">
        <path d="M-10 0h20" :stroke="series.colour" stroke-width="2.6"/>
        <path :d="series.marker" fill="white" :stroke="series.colour" stroke-width="2"/>
        <text x="16" y="5">{{series.label}}</text>
      </g>
      <polyline :points="series.values.map((v,i)=>[leadX(i),forecastY(v)].join(',')).join(' ')" :stroke="series.colour" stroke-width="2.5"/>
      <path v-for="(v,i) in series.values" :key="i" :transform="'translate('+leadX(i)+' '+forecastY(v)+')'" :d="series.marker" :stroke="series.colour" stroke-width="1.9" fill="white"/>
    </g>
    <text v-for="i in 7" :key="i" :x="leadX(i-1)" y="178" text-anchor="middle">{{i}}</text>

    <text class="heading" x="541" y="210">Squared transport distance</text>
    <g v-for="({label,sample},i) in steps" :key="label" :transform="'translate(0 '+(250+49*i)+')'">
      <text x="599" y="5" text-anchor="end">{{label}}</text>
      <rect x="609" y="-11" :width="sample.cost*barScale" height="22" fill="#93afbc"/>
      <rect x="609" y="-11" :width="sample.shift*barScale" height="22" fill="#254c68"/>
      <text :x="616+sample.cost*barScale" y="5" font-weight="600">{{sample.cost.toFixed(1)}}</text>
    </g>
    <g class="key" transform="translate(555 336)">
      <rect width="19" height="12" fill="#254c68"/><text x="27" y="11">Squared mean shift</text>
      <rect y="23" width="19" height="12" fill="#93afbc"/><text x="27" y="34">Centred transport cost</text>
    </g>
  </svg>
</template>

<style scoped>
.sampler-plot text {font-size:15px;font-variant-numeric:tabular-nums}
.sampler-plot .key text {font-size:14px}
.sampler-plot .heading {font-size:18px;font-weight:600}
.sampler-plot .gridline {stroke:#d4e0e7;stroke-width:1}
.sampler-plot polyline {fill:none;stroke-linecap:round;stroke-linejoin:round}
</style>
