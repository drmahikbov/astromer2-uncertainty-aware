# Simulator development guide

## Objective

Simulators generate independent parameter-observation pairs

$$
\theta_j\sim\pi(\theta),
\qquad
X_j\sim p(X\mid\theta_j),
$$

for ASTROMER representation learning and downstream
Neural Posterior Estimation.

## Step 1 — Define the generative model

Specify:

- Physical parameters and their prior distribution.
- Deterministic signal model.
- Observation timestamp distribution.
- Measurement noise and reported uncertainties.

For independent Gaussian observations,

$$
y_i=f_\theta(t_i)+\sigma_i\epsilon_i,
\qquad
\epsilon_i\sim\mathcal N(0,1).
$$

The observation matrix must have the format

$$
X=(\mathbf t,\mathbf y,\boldsymbol\sigma)
\in\mathbb R^{L\times3}.
$$

Use $L=200$ for the current ASTROMER experiments.

## Step 2 — Implement the simulator

Create a new Python module in this directory, meaning in `astromer2/lightcurve_npe/simulators/` and inherit
from `BaseSimulator`. Note that all the below methods are not strictly necessary to be reimplemented, that is they're not all abstract methods.

```python
from .base import BaseSimulator

class NewSimulator(BaseSimulator):

    parameter_names = ("parameter_1", "parameter_2")

    def __init__(self, seed=None):
        ...

    def sample_prior(self, n):
        ...

    def simulate(self, theta):
        ...

    def log_prior(self, theta):
        ...

    def log_likelihood(self, theta, light_curve):
        ...
```

Furthermore, new simulators can be instantiated as follows:

```python
class PeriodicSimulator(BaseSimulator):
    ...

class UnknownFrequencySimulator(BaseSimulator):
    ...

class MultiPeriodicSimulator(BaseSimulator):
    ...

class StochasticProcessSimulator(BaseSimulator):
    ...

class AstrophysicalSimulator(BaseSimulator):
    ...
```

Use an instance-specific NumPy random generator:

```python
self.rng = np.random.default_rng(seed)
```

The required output shapes are:

| Method | Output |
|---|---|
| `sample_prior(n)` | `(n, p)` |
| `simulate(theta)` | `(200, 3)` |
| `log_prior(theta)` | Scalar |
| `log_likelihood(theta, X)` | Scalar |

Here, `p = len(parameter_names)`.

The existing `generators/` package provides reusable
signal and noise components.

## Step 3 — Implement reference posterior computation

The reference posterior is defined by

$$
p(\theta\mid X)
=
\frac{p(X\mid\theta)\pi(\theta)}
{\int p(X\mid\vartheta)\pi(\vartheta)\,d\vartheta}.
$$

For independent Gaussian measurement noise,

$$
\log p(X\mid\theta)
=
-\frac12\sum_{i=1}^{L}
\left[
\frac{(y_i-f_\theta(t_i))^2}{\sigma_i^2}
+\log(2\pi\sigma_i^2)
\right],
$$

up to parameter-independent contributions from the
timestamp and uncertainty distributions.

Use an analytical posterior whenever available.
Otherwise, provide a validated numerical approximation.

The `GaussianNoisePosterior` implementation in
`reference_posteriors.py` can be reused for suitable
low-dimensional problems with bounded parameter support.

Reference posteriors need not be Gaussian.

### Stochastic LPV

`stochastic_lpv.StochasticLPVSimulator` models two independently driven damped
oscillators, an Ornstein–Uhlenbeck background, a fixed magnitude baseline and
heteroscedastic measurement noise. It draws from their combined Gaussian
covariance directly at the observed timestamps.

The uniform prior assigns equal mass to the ordered rows of `theta_grid`.
Each row stores period and coherence in days. Period is the outer axis and
coherence divided by period is the inner axis. `reference_posterior(curve)`
returns one probability per grid row. `reference_log_probs(curves)` returns
the corresponding batched log probabilities.

The period range, coherence range, component amplitudes and observing design
are configurable assumptions in `StochasticLPVConfig`. The observing design
uses synthetic gaps and uncertainties.

## Step 4 — Validate the simulator

Verify:

- Reproducibility with identical seeds.
- Correct prior sample dimensions.
- Finite observations and positive uncertainties.
- Sorted observation timestamps.
- Agreement between simulated noise and specified noise.
- Correct likelihood implementation.
- Numerical accuracy of reference posteriors.

## Step 5 — Generate datasets

Assign a unique simulator identifier, e.g. `periodic_v2`.

Generate independent splits:

- `finetune_train`
- `finetune_val`
- `npe_train`
- `npe_val`
- `test`

Save each split as `<split>.npz` under
`my-notebooks/data/synthetic/<simulator_id>/` relative to the `astromer2`
repository root. For example, save the training split for `periodic_v2` at
`my-notebooks/data/synthetic/periodic_v2/npe_train.npz`.

The existing `periodic_v1` files are directly under
`my-notebooks/data/synthetic/`. To use a new simulator's splits, point the
downstream notebook's `DATA_DIR` at that simulator's subdirectory.

Each split must contain at least:

| Array | Shape |
|---|---|
| `curves` | `(N, L, 3)` |
| `theta` | `(N, p)` |

Reference posterior information must be provided in a
documented format.

Record the simulator configuration, parameter names,
prior specification and random seeds.

Do not overwrite datasets belonging to another simulator.

## Step 6 — Handoff

Provide the generated datasets and simulator configuration
to the ASTROMER maintainer.

The ASTROMER encoder should not require modifications
when the underlying physical simulator changes, provided
the observation format remains compatible.

Coordinate the reference posterior format and parameter
dimension with the NPE maintainer.
