---
theme: default
title: How ASTROMER represents a light curve
colorSchema: light
transition: none
layout: default
class: astromer-ii observation
fonts:
  sans: Inter
  local: [Inter]
---

# What does ASTROMER see?

Our ASTROMER baseline, **M0**, reads the time $t_i$ and magnitude $y_i$ of each observation $i$.

<img class="curve" src="/figures/astromer/light-curve.svg" alt="The 200 observations of simulated curve 1338. Point 100 has time 52.35 and magnitude −0.47." />

<v-click>

We subtract the curve means $\bar t$ and $\bar y$, then add two vectors of length 256.

$$
\underbrace{\mathbf h_i^{(0)}}_{\text{initial embedding}}
=
\underbrace{f(y_i-\bar y)}_{\text{learned magnitude vector}}
+
\underbrace{g(t_i-\bar t)}_{\text{sinusoidal time vector}}
$$

</v-click>

<!--
**Notes**

- Start with the question from Part I. Where could we give the network the error bars? Follow the orange point through the baseline first.
- We use a new simulated star for this section. The orange point is observation 100, at time 52.35 with magnitude −0.47. M0 has no input for its reported error.
- [click] The function f is a learned linear layer with a bias. The function g evaluates sines and cosines at different frequencies. Both return 256 numbers. Addition happens coordinate by coordinate.
- The superscript zero means before the first transformer block. There are 200 vectors, one per timestamp. They still describe individual measurements.
- M0 starts from the pretrained ASTROMER 2 model and continues reconstruction training on simulated curves. We then freeze it and extract these features without masking.


**Sources**

- Project notebooks 02_dataset_generation.ipynb, split seeds and generate_dataset, and 11_posterior_evaluation.ipynb, show_posteriors. Curve 1338 is the middle example by mean measurement uncertainty.
- ASTROMER 2 fork, src/data/preprocessing.py, standardize, and src/layers/encoders.py, Encoder.input_format. Project file lightcurve_npe/encoder/extractor.py, Astromer2Extractor.extract.
-->

---
layout: default
class: astromer-ii query
---

# Which observations help point 100?

A self-attention head compares point 100 with every observation $j$, including itself.

In the first block, three learned maps $Q$, $K$ and $V$ each turn 256 numbers into 64.

$$
\underbrace{\mathbf q_{100}=Q(\mathbf h_{100}^{(0)})}_{\text{query from point 100}}
\qquad
\underbrace{\mathbf k_j=K(\mathbf h_j^{(0)})}_{\text{key from point }j}
\qquad
\underbrace{\mathbf v_j=V(\mathbf h_j^{(0)})}_{\text{value from point }j}
$$

<v-click>

The query and key give each observation a match score $s_j$.

$$
s_j=\frac{\mathbf q_{100}\cdot\mathbf k_j}{\sqrt{64}}
$$

**A higher score gives the value vector more weight.**

</v-click>

<!--
**Notes**

- Return to the orange point. Before attention, its embedding only encodes its own centred measurement and time. Now the model can use the rest of the light curve.
- Imagine asking which observations look relevant to point 100. The query represents what point 100 seeks. A key describes a possible match. A value contains the information that the point can contribute.
- Each map is a linear layer with a bias. All positions use the same three maps within one head. The query here is a vector, distinct from the probability density we use for inference.
- [click] The dot product is a single number. Dividing by the square root of the vector length keeps scores on a manageable scale. Here we divide by eight.
- This is one head and one target. Every observation gets its own turn as the target. Four heads operate in parallel in each of the six blocks.


**Sources**

- ASTROMER 2 fork, src/layers/attention.py, HeadAttentionMulti.call and scaled_dot_product_attention. Notebook 04_pretrained_model.ipynb, four attention heads of dimension 64, no temperature adjustment.
- Project file lightcurve_npe/encoder/extractor.py, extraction without artificial masking.
-->

---
layout: default
class: astromer-ii attend
---

# How do scores become a weighted average?

Take three observations and one coordinate $v_j$ of each value vector.

<div class="toy-caption">Example for a single attention head</div>

| Observation $j$ | Match score $s_j$ | Weight $w_j$ | Feature $v_j$ | Contribution $w_jv_j$ |
|---|---:|---:|---:|---:|
| 1 | $\ln 6$ | $0.6$ | $2$ | $1.2$ |
| 2 | $\ln 3$ | $0.3$ | $-1$ | $-0.3$ |
| 3 | $0$ | $0.1$ | $4$ | $0.4$ |

<v-click>

$$
\underbrace{w_j=\frac{e^{s_j}}{e^{s_1}+e^{s_2}+e^{s_3}}}_{\text{softmax over observations}}
\qquad
\underbrace{\sum_{j=1}^{3} w_jv_j=1.2-0.3+0.4=\mathbf{1.3}}_{\text{one output feature}}
$$

**Each of the six transformer blocks combines four attention heads.**

</v-click>

<!--
**Notes**

- Here we use invented numbers so the audience can do the arithmetic. Fix one target position. Each source position j offers one feature value in this example.
- The head creates a query for the target and a key and value for each source. Each comes from a learned linear transformation. A query describes what the target seeks. A key describes what a source offers. A value carries the information to combine.
- A different target point can change the query and therefore all three scores.
- [click] Exponentiating the three scores gives 6, 3 and 1. Divide by ten to get the weights, then sum the weighted values.
- A real head combines 64 features across the 200 positions. One block merges four heads and applies a small neural network at each position. The block also uses residual connections and normalization.
- Attention weights measure a learned match. The instrument’s error estimates never enter this baseline calculation.


**Sources**

- ASTROMER 2 fork, src/layers/attention.py, scaled_dot_product_attention and HeadAttentionMulti.call, and src/layers/attblock.py, AttentionBlock.call.
- Project notebook 04_pretrained_model.ipynb, MACHO checkpoint configuration. The three scores and scalar values are illustrative.
-->

---
layout: default
class: astromer-ii pooling
---

# One curve gives us seven vectors

At depth $k$, we average 200 vectors $\mathbf h_i^{(k)}$, one per observation $i$.

$$
\underbrace{\mathbf r_k=\frac{1}{200}\sum_{i=1}^{200}\mathbf h_i^{(k)}}_{\text{mean of the observation vectors at depth }k}
\qquad k=0,\ldots,6
$$

<v-click>

<img class="heat" src="/figures/astromer/pooled-features.svg" alt="Seven rows of mean features for curve 1338. Positive values appear in teal and negative values in orange." />

Depth 0 is the initial embedding. Each row shows the **first 8 of 256 features**.

</v-click>

<!--
**Notes**

- In the first row we average the initial vectors. In the next row we average the vectors after the first block. Repeat up to block six.
- This step is mean pooling. Every observation in this 200-point simulation has equal weight in that average. Attention has already mixed information across positions inside each block.
- [click] Read the first column vertically. It shows how the average of a single coordinate changes as we go deeper. Teal indicates a positive value and orange a negative value. Each cell is a feature, not a probability.
- Seven rows come from seven depths. Four attention heads work inside each block.
- We keep all 256 columns. Only eight fit comfortably on the screen.


**Sources**

- Project file lightcurve_npe/encoder/extractor.py, Astromer2Extractor.extract, initial embedding and valid-position mean pooling.
- M0 validation export npe_val.npz, pooled[1338, :, :8] and layer_names. Values rounded to two decimals.
-->

---
layout: default
class: astromer-ii aggregate
---

# How much weight does each depth get?

We learn a score $\gamma_k$ for each depth $k$. Its weight $\alpha_k$ stays the same across stars.

$$
\underbrace{\alpha_k = \frac{e^{\gamma_k}}{e^{\gamma_0}+\cdots+e^{\gamma_6}}}_{\text{softmax over depths}}
\qquad
\underbrace{\mathbf z=\sum_{k=0}^{6}\alpha_k\mathbf r_k}_{\text{one summary per curve}}
$$

<v-click>

<img class="weights" src="/figures/astromer/weights.svg" alt="Weights after training on 50,000 simulations. Blocks three and four have weights of 22.94 and 22.85 percent." />

After training on 50,000 simulations, **blocks 3 and 4 get 45.8% of the weight.**

</v-click>

<!--
**Notes**

- Earlier, the attention head chose a different mix of observations for each target point. Here the posterior network learns one mix of depths for the entire dataset.
- The denominator sums over all seven depths. Starting the seven scores at zero gives each depth a weight of one seventh.
- The weighted sum returns one vector of length 256. The pooling weights and the posterior network learn together while ASTROMER stays fixed.
- [click] Block 3 gets 22.94% and block 4 gets 22.85%. Together they get 45.79%. This describes the mixing coefficients. It does not measure how much scientific information each block contains.


**Sources**

- Project file lightcurve_npe/posterior/aggregator.py, GammaAggregator.weights and forward.
- Notebook 11_posterior_evaluation.ipynb, assess output for M0 with 50,000 training simulations, epoch 73. These are the seven normalized weights in the notebook’s “Gamma weights” line.
-->

---
layout: default
class: astromer-ii density
---

# Five numbers describe a Gaussian posterior

We want the sine and cosine coefficients $\theta=(a,c)^\top$ of the star’s periodic signal.

<div class="split">
<div>

### What goes into the network?

The 256 features in $\mathbf z$ and the two curve means $m=(\bar t,\bar y)$. We standardize the two means using training data.

<v-click>

### What comes out?

**Two numbers** locate the centre $\boldsymbol\mu$.

**Three more** determine the spread and tilt through the covariance matrix $C$.

</v-click>

</div>
<div>
<img class="gauss" src="/figures/astromer/gaussian.svg" alt="An illustrative two-dimensional Gaussian with 50 percent and 90 percent credible regions, tilted upward around the mean." />
<div class="fig-note">Illustrative Gaussian credible regions</div>
</div>
</div>

<v-click>

$$
\underbrace{q_\phi(\theta\mid\mathbf z,m)=\mathcal N(\theta\mid\boldsymbol\mu,C)}_{\text{Gaussian posterior from a network with parameters }\phi}
$$

</v-click>

<!--
**Notes**

- Our neural posterior estimator is a multilayer perceptron, the kind of network you already know. It takes 258 numbers and has two hidden layers of 128 units each.
- The metadata m contains the means across time and magnitude separately. The network standardizes each of those two numbers using the corresponding training-set mean and standard deviation. In our notation q includes this fixed transformation.
- [click] The location is the predicted mean of a and c. The two-dimensional covariance has three distinct entries. The network actually produces the three entries of a lower triangular factor with positive diagonal. Multiplying that factor by its transpose gives a valid covariance matrix.
- Look at the two ellipses. The inner one encloses half of the probability, the outer one encloses 90%. This plot is a teaching example.
- [click] The symbol q denotes the estimated distribution. The two parameters of the periodic signal are unknown. The network weights φ determine how to make an estimate from the input.
- Our simulator gives a Gaussian posterior for the full data. Conditioning on a summary can produce a more complex distribution, so a Gaussian estimator is a modelling choice.


**Sources**

- Project file lightcurve_npe/posterior/gaussian.py, GaussianNPE.__init__ and forward. Notebook 11_posterior_evaluation.ipynb, rows and fit_full.
- The illustration uses an example Gaussian with mean (0.12, 0.06) and lower triangular factor with rows (0.76, 0) and (0.36, 0.43).
-->

---
layout: default
class: astromer-ii training
---

# How do we train the posterior estimator?

In neural posterior estimation (NPE), we train on curves with known coefficients $\theta^\star$.

<div class="loss-example">

$$
\underbrace{-\log q_\phi(\theta^\star\mid\mathbf z,m)}_{\text{loss for one simulated star}}
$$

If the network assigns more density to the true pair $\theta^\star$, the **loss falls**.

</div>

<v-click>

| Model component | Role in training |
|---|---|
| ASTROMER encoder | Its weights stay fixed. |
| Depth scores $\gamma$ and network weights $\phi$ | We fit both to minimize the average loss. |
| Exact Bayesian posterior | We save it for evaluation. |

</v-click>

<!--
**Notes**

- This is neural posterior estimation, or NPE. A simulator draws a pair of coefficients and produces noisy measurements. Those measurements give us a summary and two means. The pair of coefficients supplies the training target.
- The star symbol marks the pair we drew. A single draw need not equal the posterior mean.
- Ask what would happen if the network always made very narrow predictions. A narrow prediction that misses the true pair assigns it very low density and incurs a large loss.
- [click] We average this loss across the 50,000 training simulations. Because the summary depends on all seven depth scores, gradients update those scores and the neural network together. ASTROMER features are already on disk.
- In expectation, minimizing the log loss learns the distribution conditional on the information we supplied, within the model’s capacity. The error bars that M0 never received can still matter for the full posterior.
- Using an exact solution for evaluation lets us test this approach before applying it to simulators for which inference is harder.


**Sources**

- Project file lightcurve_npe/posterior/gaussian.py, GaussianNPE.loss. Notebook 11_posterior_evaluation.ipynb, rows and fit_full for the 50,000-simulation M0 run.
-->

---
layout: default
class: astromer-ii result
---

# How well does M0 recover this star’s posterior?

Both ellipses enclose **90% probability** for the coefficients $a$ and $c$ of our example star.

<div class="compare">
<div class="panel-view">
<img class="panel-source" src="/figures/astromer/validation.png" alt="For simulated curve 1338 the blue 90 percent M0 ellipse is wider than the black analytical ellipse. Both include the true pair of coefficients." />
</div>
<div class="explain">

<span class="blue">Blue ellipse</span>  
M0 posterior estimate

<span class="black">Black ellipse</span>  
Exact Bayesian posterior

<span class="red">Red cross</span>  
Generating pair $(a,c)$

</div>
</div>

<v-click>

**Both regions contain the true pair. M0 gives a much wider range.**

</v-click>

<!--
**Notes**

- This is curve 1338 from the start of the section. Among the 4,744 evaluation curves, it is the example at the median rank of mean reported uncertainty. We chose it by noise level, before assessing the posterior fit.
- The horizontal coordinate a multiplies the sine and the vertical coordinate c multiplies the cosine. The small blue and black dots mark the respective posterior means. The true pair is approximately (−0.657, 1.710).
- Ask whether checking only that the truth lies inside the blue ellipse would have caught the problem.
- [click] The centres are close for this example. The blue ellipse is wider and has a stronger tilt. A single example cannot tell us how often the regions cover the truth, or how much of the difference comes from missing uncertainty information.
- Next we can test what changes when we give the encoder the error bars and compare over many curves.


**Sources**

- Notebook 11_posterior_evaluation.ipynb, show_posteriors, original centre panel for curve 1338. The complete notebook figure is in public/figures/astromer/validation.png.
- Notebook 11, assess, excludes the first 256 validation curves used for model selection. M0 uses 50,000 training simulations. The validation file npe_val.npz supplies the generating coefficients.
-->
