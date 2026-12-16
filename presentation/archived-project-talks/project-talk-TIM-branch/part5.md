---
theme: default
title: What should an encoder preserve?
colorSchema: light
transition: none
layout: default
class: a5 audit
fonts:
  sans: Inter
  local: [Inter]
---

# Did M0 really hide the missing values?

We changed 256 magnitudes marked as hidden, leaving the visible inputs and the attention mask fixed.

<div class="prompt">Should a reconstruction change if we edit only the hidden values?</div>

<v-click>

| Change to the hidden inputs | Largest change in an M0 prediction |
|---|---|
| Add 3 magnitudes to each value | **4.11 magnitudes** |
| Replace each value with zero | **5.38 magnitudes** |

<div class="small">Each comparison uses the original prediction at the same hidden position in one batch.</div>

</v-click>

<v-click>

**Hidden values still influenced M0.** M1 replaced them with a learned token, so the two encoders faced different reconstruction tasks.

</v-click>

<style>
.slidev-layout.a5 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a5 h1 { font-weight:650; font-size:36px; line-height:1.15; letter-spacing:-.035em; color:#123b58; margin:0 0 18px; }
.a5 p { line-height:1.4; opacity:1; margin:14px 0; }
.a5 strong { color:#006e70; font-weight:600; }
.a5 .small { color:#425f73; font-size:16px; line-height:1.38; }
.a5 table { width:100%; border-collapse:collapse; font-size:19px; margin:24px 0; }
.a5 th,.a5 td { border-bottom:1px solid #cad9e1; padding:11px 10px; line-height:1.32; text-align:left; }
.a5 th { color:#123b58; font-size:18px; font-weight:600; }
.a5 th:first-child,.a5 td:first-child { padding-left:0; }
.a5.audit .prompt {font-size:22px; font-weight:600; color:#123b58; margin:25px 0 12px;}
.a5.audit table {margin:17px 0 12px;}
.a5.audit td,.a5.audit th {padding:12px 6px;}
.a5.audit td:last-child,.a5.audit th:last-child {text-align:center;}
.a5.audit td strong {color:#aa4216;}
.a5.audit .small {margin-bottom:25px;}
</style>

<!--
**Notes**

- We just saw the model ignore a change that should matter. Here is the reverse problem. A hidden magnitude should have no direct influence on its own reconstruction.
- [click] In the synthetic loader, the 256 hidden input values exactly matched the corresponding targets. Adding three to each hidden input changed M0’s predictions at hidden positions by as much as 4.112 magnitudes. The attention mask stayed fixed.
- Replacing those inputs with zeros changed M0’s predictions by up to 5.384 magnitudes compared with the unmodified input. Each value in the table is a maximum absolute difference at a hidden position, measured after preprocessing.
- [click] M1 replaces the hidden inputs with a learned mask token. A separate issue remains because preprocessing uses the mean of the whole curve. We held that mean fixed in this check.
- This diagnosis concerns our local input path. It cannot tell us how the original authors ran pretraining. It also differs from reusing the same stars across training and evaluation.


**Sources**

- 09_uncertainty_embedding(1).ipynb, masked input construction and perturbation, zero-replacement check on P0, and native P0 and M0 sensitivity measurements.
- 10_finetune_variants_ready.ipynb, learned token replacement before the encoder.
-->

---
layout: default
class: a5 design
---

# How would we isolate the effect of error bars?

We would start all three encoders from the same pretrained weights and hide the same measurements with a learned mask token.

| Proposed comparison | Where do error bars enter? |
|---|---|
| M0-T · Matched baseline | Nowhere |
| M1 · Embedding | At the input to the first layer |
| M2 · Value gating | When attention combines observations |

<v-click>

**Match the training budgets.** Freeze each encoder and fit its posterior network on the same simulations.

**Compare the same 5,000 test stars.** Which method comes closest to the exact posterior on average?

</v-click>

<style>
.slidev-layout.a5 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a5 h1 { font-weight:650; font-size:36px; line-height:1.15; letter-spacing:-.035em; color:#123b58; margin:0 0 18px; }
.a5 p { line-height:1.4; opacity:1; margin:14px 0; }
.a5 strong { color:#006e70; font-weight:600; }
.a5 .small { color:#425f73; font-size:16px; line-height:1.38; }
.a5 table { width:100%; border-collapse:collapse; font-size:19px; margin:24px 0; }
.a5 th,.a5 td { border-bottom:1px solid #cad9e1; padding:11px 10px; line-height:1.32; text-align:left; }
.a5 th { color:#123b58; font-size:18px; font-weight:600; }
.a5 th:first-child,.a5 td:first-child { padding-left:0; }
.a5.design table {margin:24px 0 25px;}
.a5.design td,.a5.design th {padding:10px 8px;}
.a5.design td:first-child,.a5.design th:first-child {padding-left:0; width:42%;}
.a5.design p {margin:15px 0;}
</style>

<!--
**Notes**

- This is a proposed comparison. M0-T would keep the learned token and omit the uncertainty input. The T stands for token. The original M0 remains useful as a historical baseline.
- Start each run independently from P0. Match preprocessing, training stars, mask draws, training budget and checkpoint selection. Check that changing hidden magnitudes after preprocessing leaves predictions unchanged in every arm.
- [click] Fit each posterior estimator with its own layer weights, using the same network architecture, tuning procedure and simulation IDs. Lock choices before evaluating the test set.
- For each star, subtract the matched baseline KL from each variant’s KL. Average the paired differences, show their uncertainty across stars and repeat training across seeds. Check coverage, region area and the performance for the most precise stars too.
- The most informative outcome would be a consistent reduction in posterior error on those precise stars. A change in the embeddings alone would leave that question open.


**Sources**

- Proposed control based on 09_uncertainty_embedding(1).ipynb and 10_finetune_variants_ready.ipynb.
- 02_dataset_generation.ipynb defines the test split. 11_posterior_evaluation.ipynb defines the Gaussian evaluation measures.
-->

---
layout: default
class: a5 closing
---

# What should a useful representation preserve?

<div class="lead">The same times and magnitudes can support different conclusions when the error bars change.</div>

<div class="result">
<div>What we found</div>
<div>For one star, tenfold error bars made the exact 90% region <strong>97.3 times larger</strong> in area. M0’s estimate stayed fixed.</div>
</div>

<div class="result">
<div>What remains open</div>
<div>Which way of using error bars brings us closer to the exact posterior for each star?</div>
</div>

<v-click>

**Accurate reconstruction alone cannot establish Bayesian sufficiency.**

A useful summary must keep the information that changes the posterior.

</v-click>

<style>
.slidev-layout.a5 { padding: 38px 54px; font-size: 20px; line-height: 1.4; color: #18384c; }
.a5 h1 { font-weight:650; font-size:36px; line-height:1.15; letter-spacing:-.035em; color:#123b58; margin:0 0 18px; }
.a5 p { line-height:1.4; opacity:1; margin:14px 0; }
.a5 strong { color:#006e70; font-weight:600; }
.a5 .small { color:#425f73; font-size:16px; line-height:1.38; }
.a5.closing .lead {font-size:25px; line-height:1.35; color:#123b58; margin:29px 0 30px; max-width:815px;}
.a5.closing .result {display:grid; grid-template-columns:213px 1fr; gap:16px; align-items:baseline; border-top:1px solid #cad9e1; padding:17px 0; line-height:1.42;}
.a5.closing .result>div:first-child {font-size:20px; font-weight:600; color:#123b58;}
.a5.closing p {margin:8px 0;}
.a5.closing p:first-of-type {margin-top:26px;}
.a5.closing p strong {font-size:22px;}
</style>

<!--
**Notes**

- We asked whether an encoder trained to fill gaps also retains the information needed for Bayesian inference. The answer depends on which distinctions it preserves.
- M0 maps the two versions of this star to identical inputs for the posterior network. Even a perfect estimator receiving only those inputs would have to give both versions the same answer.
- [click] A summary is sufficient for this inference problem when conditioning on it gives the same posterior as conditioning on the full observations. The example shows exactly which distinction the baseline discards.
- We have demonstrated a limitation of this pipeline on the periodic simulator. We still have to measure the size of the improvement, if any, from M1 and M2. For a more realistic simulator we could test calibration on simulated stars and use numerical reference posteriors where feasible.
- A question for the audience is what extra information they would keep if they could add only one input to the encoder.


**Sources**

- Part IV, curve 1338. The analytical posterior under the rescaled measurement errors gives a 90% region area ratio of 97.285. The M0 input uses the representation and time and magnitude means from 08_gamma_training.ipynb.
- 11_posterior_evaluation.ipynb reports completed M0 results and pending M1 and M2 representations.
-->
