# Simulation research directions

## Objective

The aim is to construct controlled simulation benchmarks for investigating whether uncertainty-aware ASTROMER representations improve downstream Neural Posterior Estimation (NPE). Increasing simulator complexity is useful insofar as it exposes limitations of the representation or posterior estimator.

The existing `PeriodicSimulator` is our baseline. New simulators should inherit from `BaseSimulator`, implement `sample_prior()` and `simulate()`, and return light curves with columns `(time, magnitude, uncertainty)`. For now, retain 200 observations per curve. Likelihood and reference posterior methods are optional, but reliable reference posteriors are particularly valuable for our experiments.

## 1. Unknown frequency — recommended next benchmark

Our current simulator uses a known frequency and two unknown coefficients. A natural extension is

$$
y_i=a\sin(2\pi f t_i)+c\cos(2\pi f t_i)+\sigma_i\epsilon_i,
\qquad \epsilon_i\sim\mathcal N(0,1),
$$

with $\theta=(a,c,f)$ and an unknown positive frequency $f$.

Unlike the current linear Gaussian problem, the joint posterior can be multimodal because different frequencies can explain the same irregularly sampled observations.

### Efficient reference posterior

Assume $\beta=(a,c)^\top\sim\mathcal N(m_0,C_0)$ independently of $f\sim\pi_f$. Define the design matrix $F_f$ with rows $(\sin(2\pi f t_i),\cos(2\pi f t_i))$ and $D=\operatorname{diag}(\sigma_i^2)$.

Conditionally on $f$, the coefficient posterior remains Gaussian:

$$
C_f=(C_0^{-1}+F_f^\top D^{-1}F_f)^{-1},
\qquad
m_f=C_f(C_0^{-1}m_0+F_f^\top D^{-1}y).
$$

Integrating out the coefficients gives

$$
p(f\mid X)\propto\pi_f(f)\,
\mathcal N(y;F_fm_0,D+F_fC_0F_f^\top),
$$

assuming timestamps and reported uncertainties are independent of the physical parameters. Thus only one-dimensional numerical integration is required. The matrix determinant lemma and Woodbury identity can avoid dense observation-space matrix inversions.

The full posterior factorises as

$$
p(a,c,f\mid X)=p(a,c\mid f,X)p(f\mid X).
$$

Reference samples can be obtained by sampling the numerical frequency marginal and then the conditional Gaussian. Check quadrature convergence, especially for narrow or separated frequency modes.

## 2. Controlled uncertainty experiments

Before increasing physical complexity further, vary the observation process while keeping the signal model fixed:

- Global noise scale: vary the absolute precision of an entire curve.
- Heteroscedasticity: vary the relative precision of individual observations.
- Structured uncertainty: concentrate high-noise observations in particular temporal intervals or signal phases.
- Irregular sampling: vary cadence and introduce observation gaps while retaining 200 observations.

These experiments distinguish whether an encoder captures absolute uncertainty, relative reliability, or both. Generate matched counterfactuals where appropriate, and distinguish changing reported uncertainties at fixed observations from resimulating noise at a different scale. The former is a sensitivity diagnostic and may fall outside the simulator's support.

## 3. More complex signal models

Possible subsequent benchmarks include sums of sinusoids, amplitude modulation, damped oscillations, and quasi-periodic or stochastic signals. Introduce one source of complexity at a time where possible, so improvements can be attributed to specific inference difficulties.

For multiple frequencies, address permutation symmetry through ordered frequencies or permutation-invariant evaluation. For stochastic latent signals, marginalise latent randomness when computing reference likelihoods where feasible. If the likelihood is unavailable, the simulator can still be used for NPE training, but posterior accuracy will require alternative validation such as simulation-based calibration and coverage.

## 4. Reuse existing components

Reuse the existing signal/noise generator abstractions and numerical posterior machinery where appropriate. For heteroscedastic noise, ensure the reported standard deviations correspond to the actual noise model. Generic bounded-domain quadrature is useful for low-dimensional problems, but exploiting conditional analytical structure is preferable when available.

## 5. Deliverables and integration

For each new simulator:

1. Implement a concrete subclass of `BaseSimulator` and document its prior, signal, timestamp and noise distributions.
2. Assign a unique simulator identifier and record the configuration and random seeds.
3. Validate reproducibility, shapes, positive uncertainties and reference posterior accuracy.
4. Generate independent fine-tuning, NPE training, validation and test splits with `curves` of shape `(N, 200, 3)` and `theta` of shape `(N, p)`.
5. Coordinate the reference posterior format with Felicitas. For non-Gaussian posteriors, moments alone are insufficient; reference samples and/or an evaluable normalised density are preferable.
6. Provide Ignacio with the datasets and configuration so all encoder variants can be evaluated on identical observations.

The current dataset exporter and Gaussian NPE still contain benchmark-specific assumptions. Coordinate changes to these interfaces before generating large datasets. Keep existing baseline artifacts intact and distribute large generated files separately from Git.

## Suggested priority

Start with unknown frequency and controlled uncertainty experiments. These offer a meaningful increase in inference difficulty while retaining a reliable reference posterior. More elaborate simulators are optional research directions, not prerequisites for the current project.
