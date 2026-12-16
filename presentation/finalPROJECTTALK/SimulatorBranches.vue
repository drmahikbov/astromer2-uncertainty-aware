<script setup>
defineProps({ focusSimulators: Boolean })

// Schematic signals show regular cycles and cycles that change over time.
const trace = fn => Array.from({length: 101}, (_, i) => [236 + 2*i, 16 - 19*fn(i/100)]).join(' ')
const simulators = [
  {
    name: 'Simple periodic simulator', y: 81, height: 44,
    curve: trace(t => Math.sin(6*Math.PI*t)),
    variants: [
      { id: 'M0', y: -55, description: 'Baseline' },
      { id: 'M1', y: 0, description: 'Uncertainty embedding' },
      { id: 'M2', y: 55, description: 'Value gating' },
    ],
  },
  {
    name: 'Stochastic simulator', y: 251, height: 58, stacked: true,
    curve: trace(t => .58*Math.sin(17*t + 1.5*Math.sin(5*t)) + .38*Math.sin(31*t) + .17*Math.cos(53*t) + .09*Math.sin(151*t)),
    variants: [
      { id: 'M0-STOCHASTIC', y: -36, description: 'Baseline' },
      { id: 'M1-STOCHASTIC-SIGMA', y: 36, description: 'Embedding + weighted loss' },
    ],
  },
]
</script>

<template>
  <svg class="branches" :class="{ focused: focusSimulators }" viewBox="0 0 840 322" role="img" aria-label="Frozen P0 weights branch by training data. The simple periodic simulator supplies M0, M1 and M2. The stochastic simulator supplies M0-STOCHASTIC and M1-STOCHASTIC-SIGMA.">
    <g class="context">
      <rect x="2" y="99" width="156" height="134" rx="8" fill="#123b58"/>
      <g transform="translate(80 130)" fill="none" stroke="#d0e9f0" stroke-width="2.5">
        <path d="M-8 0V-6a8 8 0 0 1 16 0v6"/>
        <rect x="-13" y="0" width="26" height="19" rx="3"/>
        <path d="M0 7v5" stroke-linecap="round"/>
      </g>
      <text x="80" y="188" class="checkpoint">P0</text>
      <text x="80" y="214" fill="#e0eff4">Frozen weights</text>
      <path class="wire" d="M158 166H184 M184 166V92Q184 81 195 81H207 M184 166V240Q184 251 195 251H207"/>
      <circle cx="184" cy="166" r="3.5" fill="#59778b"/>
    </g>
    <g v-for="sim in simulators" :key="sim.name" class="simulator" :transform="'translate(0,' + sim.y + ')'">
      <path class="inlet" d="M205 -5L214 0L205 5Z" fill="#59778b"/>
      <rect x="218" y="-54" width="236" height="108" rx="7" fill="#f4f8fa" stroke="#b7ccd8"/>
      <text x="336" y="-22" class="sim-name">{{ sim.name }}</text>
      <polyline :points="sim.curve" fill="none" stroke="#007776" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/>
      <g class="context">
        <path class="wire" d="M454 0H478"/>
        <circle cx="478" cy="0" r="3.5" fill="#59778b"/>
        <g v-for="(variant, i) in sim.variants" :key="variant.id" :class="i === 0 ? 'baseline' : 'aware'">
          <path class="wire" :d="'M478 0V' + variant.y + 'H496'"/>
          <g :transform="'translate(0,' + variant.y + ')'">
            <path d="M494 -5L503 0L494 5Z" fill="#59778b"/>
            <rect x="507" :y="-sim.height/2" width="331" :height="sim.height" rx="6"/>
            <text :x="sim.stacked ? 672 : 543" :y="sim.stacked ? -3 : 7" class="model">{{ variant.id }}</text>
            <path v-if="!sim.stacked" d="M579 -13V13" stroke="#a8c7cf"/>
            <text :x="sim.stacked ? 672 : 709" :y="sim.stacked ? 18 : 6" :class="{ detail: sim.stacked }">{{ variant.description }}</text>
          </g>
        </g>
      </g>
    </g>
  </svg>
</template>

<style scoped>
.branches { display: block; width: 100%; margin: 18px 0; text-anchor: middle; font-size: 18px; fill: #18384c; }
.branches .checkpoint { font-size: 33px; font-weight: 700; fill: white; }
.branches .sim-name { font-size: 17.5px; font-weight: 600; fill: #123b58; }
.branches .wire { fill: none; stroke: #59778b; stroke-width: 2; stroke-linejoin: round; }
.branches .baseline rect { fill: #edf3f7; stroke: #b7ccd8; }
.branches .aware rect { fill: #e4f1ef; stroke: #92c5c0; }
.branches .model { font-weight: 700; fill: #123b58; }
.branches .aware .model { fill: #006e70; }
.branches .detail { font-size: 16px; }

.focused .context, .focused .inlet { filter: grayscale(1); opacity: .38; }
.focused .simulator > rect { fill: #eef8f6; stroke: #007776; stroke-width: 2; }
.focused .sim-name { font-size: 18px; font-weight: 700; }
.focused .simulator > polyline { stroke-width: 2.8; }
</style>
