<script setup lang="ts">
defineProps<{ variant: 'M1' | 'M2' }>()
</script>

<template>
  <svg viewBox="0 0 350 406" class="enc-diagram" role="img" aria-label="Five observations pass through L encoder blocks with residual connections. Each observation has one contextual output vector.">
    <g v-for="(token,i) in ['x₁','x₂','x₃','x₄','x₅']" :key="token" :transform="'translate('+(35+70*i)+',0)'">
      <rect x="-32" y="1" width="64" height="29" rx="4" class="enc-grey"/>
      <text y="21" class="emath">{{ token }}</text>
      <path d="M0 30V38" class="enc-wire"/>
    </g>
    <path d="M35 38H315 M175 38V48" class="enc-wire"/>
    <rect x="42" y="48" width="266" height="36" rx="5" :class="variant === 'M1' ? 'changed' : 'enc-blue'"/>
    <text x="175" y="72" font-weight="600" :class="{ 'has-addition': variant === 'M1' }"><tspan class="base-label">Embedding + position</tspan><tspan v-if="variant === 'M1'" class="addition"> + error</tspan></text>
    <g>
      <rect x="4" y="100" width="342" height="242" rx="9" fill="none" stroke="#8aa3b3" stroke-dasharray="5 4"/>
      <rect x="14" y="90" width="132" height="19" fill="white" class="label-background"/>
      <text x="80" y="105" class="enc-caption-text">Encoder block</text>
      <path d="M175 84V126 M175 164V181" class="enc-wire"/>
      <path d="M175 115H23 V197 H45 M39 193L45 197L39 201" class="enc-skip"/>
      <circle cx="175" cy="115" r="2.4" fill="#466679"/>
      <rect x="46" y="126" width="258" height="38" rx="5" :class="variant === 'M2' ? 'changed' : 'enc-teal'"/>
      <text x="175" y="151" class="enc-value-text" :class="{ 'has-addition': variant === 'M2' }"><tspan class="base-label">Self-attention</tspan><tspan v-if="variant === 'M2'" class="addition"> with gating</tspan></text>
      <rect x="46" y="181" width="258" height="33" rx="5" class="enc-grey"/>
      <text x="175" y="203">Residual sum + layer norm</text>
    </g>
    <g>
      <path d="M175 214V237 M175 275V292" class="enc-wire"/>
      <path d="M175 225H23 V308 H45 M39 304L45 308L39 312" class="enc-skip"/>
      <circle cx="175" cy="225" r="2.4" fill="#466679"/>
      <rect x="46" y="237" width="258" height="38" rx="5" class="enc-purple"/>
      <text x="175" y="262" class="enc-query-text">Feed-forward network</text>
      <rect x="46" y="292" width="258" height="33" rx="5" class="enc-grey"/>
      <text x="175" y="314">Residual sum + layer norm</text>
    </g>
    <g>
      <path d="M175 325V355 M35 355H315" class="enc-wire"/>
      <path d="M175 333H325V115H180" class="enc-skip" stroke-dasharray="5 3"/>
      <path d="M186 111L179 115L186 119" class="enc-skip"/>
      <rect x="304" y="210" width="40" height="25" fill="white" class="label-background"/>
      <text x="324" y="228" class="emath">× L</text>
      <g v-for="i in 5" :key="i" :transform="'translate('+(i*70-35)+',0)'">
        <path d="M0 355 V364" class="enc-wire"/>
        <rect v-for="j in 6" :key="j" :x="(j-3.5)*8-3.3" y="364" width="6.6" height="17" rx="1.2" fill="#007776" :opacity="0.32+0.12*((i*3+j*5)%6)"/>
      </g>
      <text x="175" y="402" class="enc-value-text">Contextual representations</text>
    </g>
  </svg>
</template>

<style scoped>
.enc-diagram :is(rect, path, circle, text):not(.changed, .has-addition, .label-background),
.has-addition .base-label { filter: opacity(.65); }
.changed { fill: #fff4f4; stroke: #c41e32; stroke-width: 1.8; }
.addition { fill: #c41e32; font-weight: 700; }
</style>
