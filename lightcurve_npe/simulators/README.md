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

---

## `harmonic_v1`: unknown period with a second harmonic

Implemented in [`harmonic.py`](harmonic.py) as `HarmonicPeriodSimulator`. `periodic_v1` (`PeriodicSimulator`) and its dataset path are unchanged.

### Generative model

With $u=\log P$ (natural log, days), $\phi_i=2\pi t_i/P$ and $\theta=(u,a_1,c_1,a_2,c_2)$:

$$
y_i=a_1\sin\phi_i+c_1\cos\phi_i+a_2\sin2\phi_i+c_2\cos2\phi_i+\sigma_i\epsilon_i .
$$

| Component | Default |
|---|---|
| Period | $u\sim\mathcal U(\log0.5,\log50)$ |
| Fundamental | $(a_1,c_1)\sim\mathcal N(0,1^2I)$ |
| 2nd harmonic | $(a_2,c_2)\sim\mathcal N(0,0.5^2I)$ |
| Schedule | 50% uniform on $[0,100]$ d, as in `periodic_v1`. 50% "nightly": 3–15 distinct integer days, every point in the same 0.2-d window starting at a random time of day shared by all nights. Always 200 points. |
| Uncertainties | $\sigma_i=s\,e^{\kappa u_i}$, $\log s\sim\mathcal U(\log0.05,\log2)$, $u_i\sim\mathcal U(-1,1)$, $\kappa=1$, the same scheme as `periodic_v1` with a wider range of $s$. |

There is no constant offset, for the same reason as in `periodic_v1`: ASTROMER centres magnitudes.

**What makes it harder.** The prior produces a mix of cases. On 400 prior draws, 75% put more than 99% of the posterior mass within 1% of the true period, 12% put less than half there, 17% are multimodal (at least two period modes with at least 1% mass each), and in 28% even the best Gaussian has KL above 1 nat. The multimodality comes from three sources:
1. **Aliases.** The nightly schedule makes $f$ and $f\pm k$ c/d nearly indistinguishable. Uniform sampling leaves weaker sidelobes.
2. **Harmonic ambiguity.** If $(a_1,c_1)\approx0$ the curve is a sinusoid at $P/2$, so $P$ competes with $P/2$. If $(a_2,c_2)\approx0$, $P$ competes with $2P$. The amplitude prior arbitrates. Under $P\leftrightarrow2P$ the coefficients change roles, so the joint posterior is multimodal in $(u,\beta)$ jointly, not only in $u$.
3. **Low SNR**, which spreads mass over many sidelobes.

### Reference posterior and its assumptions

$p(\theta\mid X)=p(u\mid X)\,\mathcal N(\beta;m_f,C_f)$ with $f=e^{-u}$. This rests on four assumptions:

* **Conditional on $f$ the model is linear-Gaussian with a conjugate prior.** $\beta$ is integrated out analytically: $\log p(y\mid f)=\log\mathcal N(y;0,D+F_fC_0F_f^\top)$, evaluated with the Woodbury identity and the determinant lemma (only 4×4 algebra). Checked against a dense $200\times200$ Gaussian to $<10^{-6}$ nats.
* **Times and reported $\sigma_i$ are independent of $\theta$.** Their density therefore cancels, as in `periodic_v1`. The reported $\sigma_i$ are taken to be the true noise standard deviations.
* **The period marginal is a 1-D integral over the bounded prior range.** It is computed on an adaptive grid (`GridSettings`):
  1. A uniform coarse grid in $f$ with spacing $1/(20\,T_\mathrm{obs})$. That gives at least 10 nodes per likelihood lobe of the 2nd harmonic.
  2. Every coarse local maximum that could lie within 40 nats of the best peak is refined by vectorised zooming to about 1e-8 c/d. "Could" includes a bound on how far the coarse grid can under-estimate a narrow peak.
  3. Each retained peak gets a 97-point local grid spanning ±8 curvature widths.
  4. Error control: any interval whose trapezoid error estimate exceeds 1e-6 of the total mass is bisected, repeatedly. The estimate is the midpoint value vs the linear interpolant. This step resolves fine likelihood structure on the flanks of broad modes, for example under 3-night schedules.
  5. The union of all nodes is integrated with the trapezoid rule.

  Peaks more than 40 nats below the best one, i.e. with relative mass below $e^{-40}$, are kept only at coarse resolution. **All modes above that threshold are preserved**, and there is no Gaussian or Laplace approximation of the marginal.
* **Samples are drawn in two stages.** $u$ comes from the piecewise-linear interpolant of $p(f\mid X)$ between nodes, the density whose integral the trapezoid rule computes. $\beta$ then comes from the exact conditional Gaussian. Normalised log-densities use the closed-form likelihood and the grid evidence: $\log p(\theta\mid X)=\log\pi(\theta)+\log p(y\mid\theta)-\log Z$.

**Validation.** `python -m pytest tests -q` runs the fast checks. `python -m lightcurve_npe.simulators.validate_harmonic` is the full report, and `harmonic_checks.py` has the building blocks. Together they cover:
* default vs a strictly finer grid (`GridSettings.refined()`);
* an independent brute-force uniform grid;
* simulation-based calibration of the reference samples, for each marginal and for the joint log-density rank;
* grid entropy vs the Monte Carlo estimate from exact log-densities.

Results on 400 prior draws (seed 12345, 255 reference samples each): default vs refined grid agree to KS 8e-6, log-evidence 3e-5, mean 8e-5 sd, entropy 7e-5 (worst case over curves). SBC χ² p-values are 0.19–0.58 per parameter and 0.90 for the joint log-density rank. Grid entropy vs MC: mean z +0.05, 0.5% of curves with |z|>3. The per-mode masses are the least stable summary (99th percentile 6e-3, worst 0.25): where two modes nearly merge, the basin split can move between grids even though the density itself agrees.

### Dataset format (`my-notebooks/data/synthetic/harmonic_v1/<split>.npz`)

| Array | Shape | Meaning |
|---|---|---|
| `curves` | `(N, 200, 3)` | time, magnitude, σ (same convention as `periodic_v1`) |
| `theta` | `(N, 5)` | `log_period, a1, c1, a2, c2` (generating values) |
| `posterior_means`, `posterior_covs` | `(N, 5)`, `(N, 5, 5)` | exact posterior moments, i.e. the moment-matched Gaussian |
| `reference_entropy` | `(N,)` | exact $H[p(\theta\mid X)]$, the NLL floor (replaces the Gaussian-entropy floor) |
| `gaussian_kl_floor` | `(N,)` | $\mathrm{KL}(p\,\Vert\,\mathcal N(\text{moments}))$, the best any Gaussian head can do |
| `reference_log_evidence` | `(N,)` | $\log p(y\mid t,\sigma)$; gives the exact normalised density at any θ |
| `reference_samples` | `(N, S, 5)` float32 | exact posterior samples (S = 512 for `debug`, `npe_val`, `test`; omitted elsewhere) |
| `reference_sample_log_density` | `(N, S)` | exact $\log p(\theta_s\mid X)$ at those samples |
| `period_mode_log_periods`, `period_mode_masses` | `(N, 8)` | period modes by decreasing mass (NaN / 0 padded) |
| `period_n_modes` | `(N,)` | number of modes with ≥ 1% mass |
| `schedule_kind`, `noise_scale` | `(N,)` | 0 uniform / 1 nightly; global σ scale $s$ (for stratified evaluation) |
| `simulator_id`, `parameter_names`, `config_json` | scalar / `(5,)` / scalar | provenance (full configuration, seed entropy and spawn key) |

`generate_dataset(sim, n, n_reference_samples=S)` dispatches to `HarmonicPeriodSimulator.generate_dataset`. For `PeriodicSimulator` it runs the original code, and the baseline output is unchanged. The full splits use the same names and sizes as notebook 02:

```bash
python -m lightcurve_npe.simulators.generate harmonic_v1 --smoke      # 8 curves per split -> harmonic_v1_smoke/
python -m lightcurve_npe.simulators.generate harmonic_v1 --workers 4  # full splits -> harmonic_v1/
```

Each split is generated in seeded blocks of 1000 curves, so the files do not depend on `--workers`. Existing files are never overwritten without `--overwrite`, and a `manifest.json` records seeds, sizes, the configuration and the git commit. Cost is about 0.6 s per curve on average (more for broad multimodal posteriors), roughly 15 CPU-hours for all 82,100 curves.

### Comparing NPE with a multimodal reference

A Gaussian head trained by maximum likelihood converges at best to the moment-matched Gaussian, which is the forward-KL projection of $p$ onto Gaussians. Report, per curve and stratified by `period_n_modes`, `schedule_kind` and `noise_scale`:

1. **Gaussian heads:** $\mathrm{KL}(\mathcal N_\text{ref}\Vert q)$ against `posterior_means` and `posterior_covs`, in closed form. This is the part the model can fix. Report it next to `gaussian_kl_floor`, the part it cannot fix. Their sum is not the forward KL to $p$, but $\mathbb E_p[-\log q]-H(p)$ is: compute it from `reference_samples`.
2. **Any head** (Gaussian, mixture, flow, ensemble): forward $\mathrm{KL}(p\Vert q)\approx\frac1S\sum_s[\log p(\theta_s\mid X)-\log q(\theta_s\mid x)]$, using `reference_samples` and `reference_sample_log_density`. Do not sample from the Gaussian reference, as notebook 10 does for `periodic_v1`.
3. **Mode allocation:** $q$'s mass within ±1% of each reference period mode, compared with `period_mode_masses`.
4. **Calibration:** SBC and coverage on `theta`. These need no reference posterior and are valid for any head.

### NPE pipeline for `harmonic_v1` (notebooks 13–15)

The `periodic_v1` notebooks 07–11 are unchanged. `harmonic_v1` has its own copies:

* **13 · NPE dataset** (TensorFlow environment): extracts representations into `representations/<DATASET>/<VARIANT>/`, passes every reference array through, and adds `reference_log_density_theta` $=\log p(\theta_j\mid X_j)$. Optionally it also writes `test_rescaled.npz`, the σ-rescaling set with exact posteriors.
* **14 · NPE training** (PyTorch environment): the estimators of notebook 10, copied unchanged, with $\dim\theta=5$. It reports the exact entropy floor, Monte Carlo forward KL over the reference samples, KL by unimodal/multimodal curves, KL above the Gaussian floor, the oracle gap and the σ-rescaling response. It exports test predictions, including `log_q_reference`.
* **15 · Validation** (NumPy only): the reference's own calibration, NPE calibration (HPD, SBC, TARP), exact KL and NLL gap, mode allocation, $W_1$ of the $\log P$ marginals, and stratification by noise, number of modes and schedule.

`DATASET` is `harmonic_v1_pilot` (5k/1k/1k curves, `generate harmonic_v1 --pilot`) or `harmonic_v1` (the full splits). `posterior/npe.py` and `gaussian.py` (notebook 08) still assume `theta_dim == 2` and are not used for `harmonic_v1`. `log_period` has bounded support: a Gaussian $q$ leaks mass outside the prior range, which is harmless for the KL estimates above.

### Paired noise checks

1. **Same latent curve, different noise:** `sim.simulate_noise_pair(theta, noise_scales)` shares times, heterogeneity modifiers and standard-normal draws, and changes only $s$. Every curve is a valid simulator draw.
2. **Fixed observations, rescaled errors:** `harmonic_checks.rescale_errors(curve, factors)` keeps times and magnitudes bit-identical. In the well-identified regime the exact posterior entropy shifts by exactly $5\log r$ and rises faster once the period becomes ambiguous. Run `python -m lightcurve_npe.encoder.error_channel_check --checkpoint <dir>` in the TensorFlow environment to apply the same perturbation to an encoder, with a magnitude-perturbation positive control. The baseline ASTROMER encoder never reads the error column. Its only σ-dependent output is the window mean `means[:, 2]`, which notebook 09 deliberately excludes.
