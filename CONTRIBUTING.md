# Research project — Contribution guidelines

## Project organisation

This repository extends ASTROMER 2 to investigate uncertainty-aware representations for simulation-based Bayesian inference.

The research implementation is organised into three independent components.

| Component | Maintainer | Directory |
|---|---|---|
| Simulation and reference posteriors | Tim | `lightcurve_npe/simulators/` |
| ASTROMER and representation learning | Ignacio | `lightcurve_npe/encoder/` |
| Neural Posterior Estimation | Felicitas | `lightcurve_npe/posterior/` |

The original ASTROMER implementation is retained under `src/` and `presentation/`.

## Responsibilities

### Simulation — Tim

- Implement and document generative models, priors and measurement noise.
- Generate independent training, validation and test datasets.
- Provide analytical or numerical reference posteriors.
- Preserve the observation format `(time, magnitude, uncertainty)`.

### Representation learning — Ignacio

- Maintain the ASTROMER integration and pretrained checkpoints.
- Implement uncertainty-aware architectural variants.
- Perform continued self-supervised pretraining.
- Extract and export frozen representations.
- Preserve the common representation dataset format.

### Posterior estimation — Felicitas

- Implement and train depth aggregation and conditional density estimators.
- Evaluate posterior accuracy, calibration and coverage.
- Compare posterior estimates across encoder variants.
- Maintain a framework-independent interface to the exported representations.

## Shared interfaces

The simulation and representation-learning components exchange NumPy datasets containing observations, generating parameters and reference posterior information.

The representation-learning and posterior-estimation components exchange NPZ datasets containing pooled ASTROMER representations, generating parameters, preprocessing metadata and reference posterior information.

Changes to these interfaces must be agreed upon by the relevant maintainers.

## Development workflow

Development takes place on separate feature branches:

- `feature/simulators`
- `feature/uncertainty-aware`
- `feature/npe`

Changes are integrated into the main branch through pull requests.

Generated datasets, pretrained weights and experimental checkpoints must not be committed directly to Git. They are distributed separately, with their corresponding configuration and provenance.

Each experiment should be reproducible from its documented configuration, simulator identifier, encoder variant and random seed.