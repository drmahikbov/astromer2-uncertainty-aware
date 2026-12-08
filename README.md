# ASTROMER 2 for uncertainty-aware posterior estimation

This repository is a research fork of [ASTROMER 2](https://github.com/astromer-science/main-code). We extend its light-curve encoder to study whether representations that account for measurement uncertainty improve neural posterior estimation (NPE). The original architecture, survey experiments, and pretrained MACHO checkpoint are the work of Donoso-Oliva et al. [Original paper](https://arxiv.org/abs/2502.02717)

## What this fork adds

- A periodic light-curve simulator with irregular sampling and heteroscedastic Gaussian noise. Its analytical posterior gives a reference for evaluating NPE.
- An ASTROMER integration for loading the pretrained checkpoint, fine-tuning a conventional-attention baseline (M0), and extracting layer-wise representations.
- A pipeline for exporting representations alongside generating parameters and analytical posterior targets, plus a notebook for training a learnable layer aggregator.

These components support the comparison of uncertainty-aware attention variants against the conventional baseline. The upstream implementation and presentation code live under `src/` and `presentation/`. For the original survey results and replication instructions, see the [upstream README](https://github.com/astromer-science/main-code#readme).

## Project layout

| Directory | Contents |
| --- | --- |
| [`lightcurve_npe/simulators/`](lightcurve_npe/simulators/) | Simulators, dataset generation, and analytical reference posteriors |
| [`lightcurve_npe/encoder/`](lightcurve_npe/encoder/) | ASTROMER loading and representation extraction |
| [`lightcurve_npe/posterior/`](lightcurve_npe/posterior/) | Layer aggregation and Gaussian posterior components |
| [`my-notebooks/`](my-notebooks/) | Notebook workflow from simulation through layer aggregation |

## Run the notebook workflow

1. Start with [the simulator](my-notebooks/01_simulator.ipynb) and [dataset generation](my-notebooks/02_dataset_generation.ipynb). The simulation notebooks use [`requirements-simulation.txt`](requirements-simulation.txt). See the [simulator guide](lightcurve_npe/simulators/README.md) for the split layout.
2. Use a Python 3.11 environment with TensorFlow 2.14 for ASTROMER. Download the authors’ MACHO v2 checkpoint and extract its configuration and weights under `weights/astromer_v2/macho/`. Then run [checkpoint loading](my-notebooks/04_pretrained_model.ipynb) or [baseline fine-tuning](my-notebooks/05_finetuning.ipynb). [Original MACHO checkpoint](https://doi.org/10.5281/zenodo.18207945)
3. Run [representation extraction](my-notebooks/06_representation_extraction.ipynb) and [NPE dataset export](my-notebooks/07_npe_dataset.ipynb). For [layer aggregation training](my-notebooks/08_gamma_training.ipynb), use a Python environment with [`requirements-npe.txt`](requirements-npe.txt).

## Checkpoints and citation

- **Original ASTROMER 2 MACHO weights.** Cite the upstream paper and download `pt_macho_v2_2025.zip` from the authors’ supplementary record. [Paper](https://arxiv.org/abs/2502.02717) · [Zenodo record](https://doi.org/10.5281/zenodo.18207945)
- **M0 fine-tuned checkpoint.** This fork’s conventional-attention baseline was fine-tuned on simulated periodic light curves. The reserved DOI will resolve after publication. [M0 Zenodo DOI](https://doi.org/10.5281/zenodo.24986593)

See the [contribution guide](CONTRIBUTING.md) for project responsibilities and integration conventions.
