# Running the research notebooks

For the default M0 experiment, run **02 → 05 → 07 → 08**. Download the original MACHO checkpoint before running 05, or place an existing M0 checkpoint in the location below and start the extraction workflow at 07 once the simulation splits exist. Notebooks 01, 03, 04, and 06 explain or check individual stages.

Start Jupyter from `astromer2/my-notebooks/` and run each notebook from top to bottom in its designated kernel. Notebooks 02–05 use relative paths for some inputs and outputs, so the kernel's working directory matters. All paths in this guide are relative to the `astromer2` repository root.

## Python environments

| Kernel | Notebooks | Dependencies |
| --- | --- | --- |
| Simulation | 01–02 | NumPy, SciPy, and Matplotlib. Install [`requirements-simulation.txt`](../requirements-simulation.txt) plus `ipykernel`. |
| ASTROMER | 03–07 | Python 3.11, TensorFlow 2.14, NumPy below 2, SciPy, Matplotlib, pandas, Polars 0.20.10, toml, joblib, tqdm, and `ipykernel`. The upstream [`requirements.txt`](../requirements.txt) covers the ASTROMER stack. Add [`requirements-simulation.txt`](../requirements-simulation.txt) and `ipykernel` for these notebooks. |
| NPE | 08 | PyTorch, NumPy, SciPy, and Matplotlib. Install [`requirements-npe.txt`](../requirements-npe.txt) plus `ipykernel`. |

Launch Jupyter using an environment with Jupyter installed, then select the kernel for the notebook you are running. If an environment already has its dependencies, you can skip the dependency-installation cells in 03 and 08.

## Files to download or generate

- **Original MACHO checkpoint (P0).** Download `pt_macho_v2_2025.zip` and extract it so `config.toml`, `weights.index`, and all `weights.data-*` shards sit directly in `weights/astromer_v2/macho/`. Keep the included `checkpoint` file alongside them. [Authors' Zenodo record](https://doi.org/10.5281/zenodo.18207945)
- **Synthetic data.** After cloning, run 02 to generate the six source `.npz` files in `my-notebooks/data/synthetic/`. It supplies fixed seeds and split sizes. These files are ignored by Git. A shared copy of the matching splits can be placed in the same directory to skip regeneration. See the [simulator guide](../lightcurve_npe/simulators/README.md) for new simulator IDs.
- **Fine-tuned checkpoint (M0).** Run 05 to produce `my-notebooks/weights/finetuned/M0/`. An existing M0 checkpoint can be used in that directory if it includes the configuration and weight files. This directory is ignored by Git.
- **NPE input files.** Run 07 to generate the representation `.npz` files from the source splits and selected checkpoint. These are separate from the raw datasets and are also ignored by Git.

## Notebook prerequisites and outputs

| Notebook | Files required before running | Files produced |
| --- | --- | --- |
| [01 · Simulator](01_simulator.ipynb) | No external files | None. Simulates curves and checks the analytical posterior in memory. |
| [02 · Dataset generation](02_dataset_generation.ipynb) | No external files | Six files in `my-notebooks/data/synthetic/`. `debug.npz` has 100 curves, `finetune_train.npz` has 20,000, `finetune_val.npz` has 2,000, `npe_train.npz` has 50,000, and `npe_val.npz` and `test.npz` each have 5,000. |
| [03 · ASTROMER integration](03_astromer_integration.ipynb) | `my-notebooks/data/synthetic/debug.npz` from 02 | None. Checks the TensorFlow data loader and masking. |
| [04 · Pretrained model](04_pretrained_model.ipynb) | `debug.npz` from 02 and the original MACHO checkpoint | None. Loads the checkpoint and demonstrates a training step and weight reset. |
| [05 · Fine-tuning](05_finetuning.ipynb) | Original MACHO checkpoint and `finetune_train.npz` and `finetune_val.npz` from 02 | M0 weights, model and experiment configs, and training history in `my-notebooks/weights/finetuned/M0/`. |
| [06 · Representation extraction](06_representation_extraction.ipynb) | `debug.npz` from 02 and the original MACHO checkpoint for the default P0 run | `representations/periodic_v1/P0/debug_representations.npz`. This notebook is a standalone check. |
| [07 · NPE dataset](07_npe_dataset.ipynb) | `debug.npz`, `npe_train.npz`, `npe_val.npz`, and `test.npz` from 02, plus the checkpoint selected by `VARIANT` | `debug_npe.npz`, `npe_train.npz`, `npe_val.npz`, and `test.npz` under `representations/periodic_v1/<VARIANT>/`. The default is M0. It extracts its own representations. |
| [08 · Gamma aggregation and NPE](08_gamma_training.ipynb) | The `npe_train.npz` and `npe_val.npz` **exported by 07** under `representations/periodic_v1/<VARIANT>/` | Model and metrics under `weights/npe/periodic_v1/<VARIANT>/gaussian/`. |

Use the same `VARIANT` in 07 and 08. Run 07 with `DEBUG = False` to export the full splits. Its separate `debug_npe.npz` export has 100 curves because its source is the 100-curve `debug.npz`. Notebook 08 still reads the train and validation exports when its own debug setting is enabled.

For the stochastic LPV experiment, [15 · Stochastic posterior evaluation](15_stochastic_posterior.ipynb)
compares the categorical and lag-aware NPEs for M0-STOCHASTIC and M1-STOCHASTIC-SIGMA.
[16 · Continuous stochastic LPV posteriors](16_stochastic_mixture.ipynb)
compares four-component mixture heads on fresh continuous prior draws and plots
the ten best and ten worst posterior fits against a numerical reference.
See the [experiment instructions](../experiments/stochastic_lpv/README.md) for the training and export commands.
