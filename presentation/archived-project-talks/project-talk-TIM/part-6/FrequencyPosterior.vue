<script setup>
import {observed, peaks, density} from './figures/modes.json'
const colours = ['#007773','#724699','#b64d12']
const xTime = i => 39+10.6*i
const px = f => 454+114*f
const py = p => 234-48*p
const curve = density.map((p,i)=>[px(3*i/(density.length-1)),py(p)].join(',')).join(' ')
function path(f) {
  return Array.from({length:291}, (_,j)=>[xTime(j/10),-14.2*Math.sin(2*Math.PI*f*.01*j)].join(',')).join(' ')
}
</script>

<template>
<svg viewBox="0 0 816 284" class="mode-plot" role="img" aria-label="The same thirty observations with three fitted sinusoids, one at each of the three dominant modes of the frequency posterior shown on the right.">
  <g text-anchor="middle" font-weight="700">
    <text x="193" y="19">One history, three plausible fits</text>
    <text x="625" y="19">Posterior density</text>
  </g>
  <g v-for="([f,p],k) in peaks" :key="k" :transform="'translate(0,'+(64+67*k)+')'">
    <path d="M39 0H347" stroke="#c9d6df" stroke-dasharray="3 4"/>
    <polyline :points="path(f)" :stroke="colours[k]" stroke-width="2.7" fill="none"/>
    <circle v-for="(v,i) in observed" :key="i" :cx="xTime(i)" :cy="-14.2*v" r="3.5" fill="#123b58" stroke="white" stroke-width=".9"/>
    <text v-for="v in [-1,1]" :key="v" x="27" :y="5-14.2*v" text-anchor="end" class="tick">{{ v < 0 ? '−1' : '1' }}</text>
  </g>
  <path d="M37 234H350" stroke="#8da6b5"/>
  <text v-for="t in [0,1,2,2.9]" :key="t" :x="xTime(10*t)" y="254" text-anchor="middle" class="tick">{{t}}</text>
  <text x="193" y="279" text-anchor="middle">Time (s)</text>
  <g v-for="p in [0,1,2,3,4]" :key="p">
    <line x1="454" x2="796" :y1="py(p)" :y2="py(p)" stroke="#cfdde5"/>
    <text x="441" :y="py(p)+5" text-anchor="end" class="tick">{{p}}</text>
  </g>
  <polygon :points="'454,234 '+curve+' 796,234'" fill="#cee9e5"/>
  <polyline :points="curve" stroke="#123b58" fill="none" stroke-width="2.4" stroke-linejoin="round"/>
  <g v-for="([f,p],k) in peaks" :key="k">
    <line :x1="px(f)" :x2="px(f)" :y1="py(p)" :y2="py(0)" :stroke="colours[k]" stroke-dasharray="4 4" stroke-width="1.7"/>
    <circle :cx="px(f)" :cy="py(p)" r="6" :fill="colours[k]" stroke="white" stroke-width="1.5"/>
  </g>
  <text v-for="f in [0,.5,1,1.5,2,2.5,3]" :key="f" :x="px(f)" y="254" class="tick" text-anchor="middle">{{f}}</text>
  <text x="625" y="279" text-anchor="middle">Frequency (Hz)</text>
</svg>
</template>

<style scoped>
.mode-plot text {font-family:KaTeX_Main,"Latin Modern Roman",serif}
.mode-plot .tick {font-size:15px}
</style>
