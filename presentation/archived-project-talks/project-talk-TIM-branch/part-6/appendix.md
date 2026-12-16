---
class: astromer-ii enc-app fc fc-proof
---

<div class="enc-apptag">Appendix 7 of 15</div>

# Why average forecasts over clean histories?

Let $Z_h$ be the future target, $\mathbf X$ the clean history and $\mathbf Y$ the measurements.

### Condition on the clean history

$$
\begin{aligned}
a_h^\star(\mathbf y)
 &=\mathbb E[Z_h\mid\mathbf Y=\mathbf y]\\
 &=\mathbb E\!\left[\mathbb E[Z_h\mid\mathbf X,\mathbf Y]\mid\mathbf Y=\mathbf y\right].
\end{aligned}
$$

If $Z_h\perp\!\!\!\perp\mathbf Y\mid\mathbf X$, the inner mean depends only on $\mathbf X$.

$$
g_h(\mathbf x)=\mathbb E[Z_h\mid\mathbf X=\mathbf x],
\qquad a_h^\star(\mathbf y)=\mathbb E[g_h(\mathbf X)\mid\mathbf y].
$$

### Approximate the clean forecast

Each frequency $f$ fixes a history $\mathbf x(f)$. For $F_{\theta,h}\approx g_h$, integrate over $f$.

$$
a_h^\star(\mathbf y)\approx\int_0^3 F_{\theta,h}(\mathbf x(f))\,p_{\mathbf y}(f)\,df.
$$

<!--
**Notes**

- Use the law of iterated expectations. Once we know the complete clean history, the independent measurement errors that produced the observed history add no information about the future target.
- In general, equality of conditional means is sufficient. Conditional independence is a convenient stronger assumption in this experiment.
- The first approximation replaces the clean conditional mean with the trained forecaster. Moving the average inside the network introduces a separate modelling choice. A nonlinear forecast head need not commute with an expectation.


**Sources**

- Project proposal, p. 1 and Appendix B on p. 3. The derivation holds separately for each lead at fixed noise variance.
-->

---
class: astromer-ii enc-app fc fc-kl
---

<div class="enc-apptag">Appendix 8 of 15</div>

# Does the mean history determine the posterior?

Fix the prior, observation times and noise variance $\sigma^2>0$. Bayes’ rule gives

$$
p_{\mathbf y}(f)\propto p_0(f)
\exp\!\left(-\frac{\|\mathbf y-\mathbf x(f)\|_2^2}{2\sigma^2}\right).
$$

$$
\|\mathbf y-\mathbf x(f)\|_2^2=\|\mathbf y\|_2^2-2\mathbf y^\top\mathbf x(f)+\|\mathbf x(f)\|_2^2.
$$

Absorb the term independent of $f$ into the normalising constant $C(\mathbf y)$.

$$
p_{\mathbf y}(f)=\frac{p_0(f)}{C(\mathbf y)}
\exp\!\left(\frac{\mathbf y^\top\mathbf x(f)-\|\mathbf x(f)\|_2^2/2}{\sigma^2}\right).
$$

For $\mathbf y$ and $\mathbf y^\prime$, the prior and the quadratic signal term cancel in the log ratio.

$$
\log\frac{p_{\mathbf y}(f)}{p_{\mathbf y'}(f)}
=\log\frac{C(\mathbf y')}{C(\mathbf y)}
+\frac{(\mathbf y-\mathbf y')^\top\mathbf x(f)}{\sigma^2}.
$$

<!--
**Notes**

- Here p is the posterior density of frequency. The vector x(f) contains the clean signal at all observation times. The same likelihood model, prior and variance apply to both measurements.
- The term containing only the data is constant as a function of frequency. After normalisation, the dot product is the only term in the exponent that depends on the observations.
- The logarithm turns the ratio into a difference. This makes the common terms cancel and leaves a function linear in the clean history, plus a constant.


**Sources**

- theory/proof_KL_div.txt, Gaussian likelihood, normalisation and log ratio.
-->

---
class: astromer-ii enc-app fc fc-kl fc-symmetry
---

<div class="enc-apptag">Appendix 9 of 15</div>

# Equal mean histories imply equal posteriors

Average the log ratio under $p_{\mathbf y}$. The clean history becomes its posterior mean.

$$
\begin{aligned}
D_{\rm KL}(p_{\mathbf y}\Vert p_{\mathbf y'})
&=\int_0^3 p_{\mathbf y}(f)\log\frac{p_{\mathbf y}(f)}{p_{\mathbf y'}(f)}\,df\\[4pt]
&=\log\frac{C(\mathbf y')}{C(\mathbf y)}
+\frac{(\mathbf y-\mathbf y')^\top}{\sigma^2}
\underbrace{\int_0^3\mathbf x(f)\,p_{\mathbf y}(f)\,df}_{\mathbf m(\mathbf y)}.
\end{aligned}
$$

### Reverse the histories and add the two divergences

The two log constants cancel. Each divergence is nonnegative.

$$
D_{\rm KL}(p_{\mathbf y}\Vert p_{\mathbf y'})
+D_{\rm KL}(p_{\mathbf y'}\Vert p_{\mathbf y})
=\frac{(\mathbf y-\mathbf y')^\top[\mathbf m(\mathbf y)-\mathbf m(\mathbf y')]}{\sigma^2}.
$$

If $\mathbf m(\mathbf y)=\mathbf m(\mathbf y')$, both divergences vanish, so **the posteriors coincide**.

<!--
**Notes**

- The mean is a vector with one value for each timestamp. The expectation of the log ratio is a Kullback–Leibler divergence.
- Exchanging the observations negates the log normaliser ratio and replaces the mean by the other posterior mean. If the means agree, both divergences are zero. Equality of the densities holds almost everywhere.
- The exact posterior mean of the history therefore determines the frequency posterior on its range. It determines expected attention in principle. Applying nonlinear attention to the mean generally gives a different result from averaging attention across histories.
- This sufficiency statement is about the exact mean for a fixed prior and noise variance. It does not bound the error of an encoder trained on a finite dataset.


**Sources**

- theory/proof_KL_div.txt, symmetrised KL argument and implications for expected attention.
-->

---
class: astromer-ii enc-app fc fc-aux
---

<div class="enc-apptag">Appendix 10 of 15</div>

# Conditional and auxiliary samplers

### Conditional UAA learns from forecast MSE

A temporal CNN produces residual patterns $\mathbf b_j$. A shared MLP maps pooled features to coefficients $a_{kj}$ and logits $\ell_k$.

$$
\mathbf x_k=\mathbf y+\sum_{j=1}^r a_{kj}\mathbf b_j,\qquad
w_k=\operatorname{softmax}_k(\boldsymbol\ell)
$$

### Auxiliary UAA adds a likelihood term

Hide a block $\mathcal M$. Each candidate predicts the missing block and the future, giving a location $\boldsymbol\mu_k$ for the joint target $\mathbf u=(\mathbf y_{\mathcal M},\mathbf Z)$.

$$
\mathcal L=\mathcal L_{\rm MSE}
-\frac{\lambda}{d}\,\mathbb E\!\left[\log\sum_{k=1}^K w_k\,t_5(\mathbf u\mid\boldsymbol\mu_k,\Sigma)\right]
$$

<div class="fc-caption">

The $t_5$ components share a diagonal scale matrix $\Sigma$. Here $d=\dim(\mathbf u)$ and $\lambda=0.1$.

</div>

<!--
**Notes**

- The CNN uses the forecaster’s position-encoded inputs. Its signed residual patterns span the perturbations. A softmax turns the candidate logits into weights. The candidate generator is deterministic given the observed history.
- The auxiliary branch masks a contiguous part of the history before constructing candidates. For each one, the component location pairs the candidate’s hidden block with the continuation from its attention state. The visible context determines the weights and diagonal scale.
- Each Student-t component has five degrees of freedom. Divide the joint negative log-likelihood by the number of scored coordinates, then add it to forecast MSE with weight 0.1. At inference the model uses the point forecast alone.


**Sources**

- Tim Rudolph, Uncertainty Is All You Need, p. 1, §2, and p. 2, §3. docs/models-and-samplers.md, General uncertainty-aware Transformers.
-->

---
class: astromer-ii enc-app fc fc-patch-impl
---

<div class="enc-apptag">Appendix 11 of 15</div>

# Where does PatchTST average candidates?

Each channel’s $K$ histories share its normalisation and patch projection.

| Dataset | Channels | History | Horizon | Patch / stride | $K$ (Cond. / Aux.) |
|:---|---:|---:|---:|---:|---:|
| ILI | 7 | 104 weeks | 36 weeks | 24 / 2 | 2 / 4 |
| Traffic | 862 | 336 hours | 96 hours | 16 / 8 | 4 / 8 |

### After the first attention sublayer

$$
\underbrace{\bar H=\sum_{k=1}^K w_k H_k}_{\text{states with residual}},
\qquad
\underbrace{\bar S=\sum_{k=1}^K w_k S_k}_{\text{attention scores before softmax}}
$$

The first feed-forward network takes $\bar H$. The next attention layer reuses $\bar S$. The remaining layers and head run once, then we undo the normalisation.

<!--
**Notes**

- Each candidate uses the centre and scale of the observed channel. Generating candidates before patch extraction keeps overlapping values consistent. Patch size and stride use each dataset’s time units.
- The model uses three encoder blocks. PatchTST carries residual attention scores between layers. The first layer averages both the states and the scores across candidate histories using the same weights.
- For Traffic, the samplers include one-hour, daily and weekly differences. The Conditional variant also learns a full-window correction.
- Auxiliary pretraining lasts two epochs for ILI and six for Traffic. Forecast-only fine-tuning sets the auxiliary weight to zero. The sine experiment instead keeps its auxiliary term during joint training.
- Undo the instance normalisation after the head. The reported MSE uses training-set standardised units across all test origins and channels.


**Sources**

- Tim Rudolph, Uncertainty Is All You Need, p. 2, §4 and Figure 2. docs/patchtst.md, Multivariate forecasting with PatchTST.
- experiments/patchtst/run.py, settings. models/patchtst/backbone.py, reference_backbone. models/patchtst/forecaster.py, first_attention, finish and forward.
-->

---
class: astromer-ii enc-app fc fc-modes
---

<div class="enc-apptag">Appendix 12 of 15</div>

# Several frequencies fit the same observations

$X_j=\sin(2\pi f t_j)$ with $f\sim\mathcal N(1.5,1^2)$ truncated to $[0,3]$ Hz and $\sigma^2=18/19$.

<FrequencyPosterior />

MCMC methods can suffer from **mode trapping**. A chain may stay near one peak and miss others separated by low-density regions.

<script setup>
import FrequencyPosterior from '/part-6/FrequencyPosterior.vue'
</script>

<!--
**Notes**

- These are the same 30 measurements in every row. Each coloured curve uses the frequency of the corresponding peak on the right. Amplitude is one and phase is zero. The prior and observation noise stay fixed for the next two plots.
- This is a different test history from the one in the main talk. It illustrates a multimodal posterior. It does not measure how often multimodality occurs.
- A dense grid covers the full frequency interval. An MCMC chain that rarely moves between modes can misrepresent their relative probability masses. This figure illustrates the posterior shape. We did not benchmark sampling algorithms here.


**Sources**

- data/datasets/noisy_sine_forecasting/h7_std1_v20_n8192/sigma_009.npz, window 1823, first 30 observations. The time step is 0.1 seconds. The frequency posterior uses 12,001 grid points and trapezoidal normalisation. See figures/modes.py.
- [Stan User’s Guide, Problematic Posteriors](https://mc-stan.org/docs/stan-users-guide/problematic-posteriors.html), discussion of transitions between modes.
-->

---
class: astromer-ii enc-app fc fc-modes
---

<div class="enc-apptag">Appendix 13 of 15</div>

# What changes when amplitude can vary?

Keep the same observations and frequency prior. Give amplitude an independent uniform prior $A\sim\mathcal U(0,2)$ in $X_j=A\sin(2\pi f t_j)$.

<img class="fc-heatmap" src="./figures/modes2d.png" alt="Joint posterior over frequency and amplitude. Three high-density regions lie near amplitude 0.5."/>

<!--
**Notes**

- This is an illustrative extension of the sine model. We still use 30 observations and independent Gaussian errors of variance 18/19. Frequency has the truncated normal prior from the previous slide. The phase is fixed at zero.
- Colour shows the joint posterior density divided by its maximum. Contours mark 30%, 60% and 90% of peak density.
- Freeing the amplitude changes which combinations of parameters fit these data. The signal used to simulate this example still has amplitude one.


**Sources**

- figures/modes.py, same noisy-sine window 1823. The amplitude prior is an illustrative modelling assumption for the appendix.
-->

---
class: astromer-ii enc-app fc fc-modes fc-volume
---

<div class="enc-apptag">Appendix 14 of 15</div>

# The joint posterior with unknown phase

<div class="fc-iso">
  <img src="./figures/modes3d.png" alt="Four distinct surfaces at 30 percent of the maximum joint posterior density over frequency, amplitude and phase."/>
  <div>

$$
X_j=A\sin(2\pi f t_j+\phi)
$$

Keep the priors for $f$ and $A$. Add an independent phase $\phi\sim\mathcal U[-\pi,\pi)$.

**Four regions** exceed 30% of the peak posterior density.

A grid with $m$ points per parameter now needs $m^3$ evaluations.

  </div>
</div>

<!--
**Notes**

- These are the same data and likelihood as on the preceding slides. As before, frequency follows a normal distribution with mean 1.5 and standard deviation one, truncated to [0, 3] Hz. Amplitude is uniform on [0, 2] and independent of phase.
- Each surface marks 30% of the maximum density. The probability enclosed by a surface depends on its shape and the density throughout its interior. Disconnected regions can merge at a lower threshold. The pale shapes are the projections onto the frequency–phase plane.
- The view zooms to the part of the prior domain containing every component at this level. We evaluate the frequency and phase coefficients and solve a quadratic for the two amplitude boundaries.
- In d dimensions a full Cartesian grid takes m to the power d evaluations. This makes direct integration increasingly costly, while separated modes can still challenge local exploration.


**Sources**

- figures/modes3d.py, same noisy-sine window 1823. The independent phase and amplitude priors are illustrative extensions for these plots.
-->

---
class: astromer-ii enc-app fc fc-sampler-example
---

<div class="enc-apptag">Appendix 15 of 15</div>

# What does the conditional sampler learn?

<SamplerComparison />

<script setup>
import SamplerComparison from '/part-6/SamplerComparison.vue'
</script>

<!--
**Notes**

- Conditional UAA, validation window 7764, noise variance 10/19, seed 5. The two history panels use different vertical scales. Thin curves show the 16 candidates, with opacity proportional to their weight. The shaded band spans the pointwise 5th and 95th posterior percentiles.
- The initial state was reconstructed from the original seed. The trained state uses the checkpoint selected at epoch 11. Mean squared deviation from the Bayes forecast fell from 0.681 to 0.029 across seven leads.
- The squared Wasserstein distance separates into the squared distance between the two mean histories and the transport cost between the centred distributions. The mean shift accounts for 95.7% of the trained cost in this example. Forecast training can reward useful features even when the candidate histories leave the physical signal range.


**Sources**

- Original sampler-comparison.png and its underlying sampler-data.npz in presentation/sampler-review. The slide uses the values bundled in figures/sampler.json.
- results/noisy_sine_forecasting/h7_std1_v20_n8192/main/level_05_seed_05/sigma_005/conditional_uaa_seed_5, checkpoint and validation diagnostics.
-->
