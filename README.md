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

## Set up a fresh clone

The commands below use [uv](https://docs.astral.sh/uv/) and Python 3.11. Run them from the checkout root, the directory containing this README.

```bash
git clone https://github.com/drmahikbov/astromer2-uncertainty-aware.git
cd astromer2-uncertainty-aware

uv venv --python 3.11 .venv-simulation
uv pip install --python .venv-simulation/bin/python -r requirements-simulation.txt ipykernel
.venv-simulation/bin/python -m ipykernel install --user --name astromer-simulation --display-name "ASTROMER Simulation"

uv venv --python 3.11 .venv-astromer
uv pip install --python .venv-astromer/bin/python -r requirements-simulation.txt \
  "tensorflow==2.14.1" "numpy<2" "polars==0.20.10" pandas toml joblib tqdm notebook ipykernel
.venv-astromer/bin/python -m ipykernel install --user --name astromer-tensorflow --display-name "ASTROMER TensorFlow"

uv venv --python 3.11 .venv-npe
uv pip install --python .venv-npe/bin/python -r requirements-npe.txt ipykernel
.venv-npe/bin/python -m ipykernel install --user --name astromer-npe --display-name "ASTROMER NPE"
```

This installs the dependencies for the fork's notebook workflow. The [upstream requirements](requirements.txt) cover the authors' broader replication workflow. You can skip the in-notebook package installation cells when using the kernels above.

## Download and place the weights

Paths below are relative to the checkout root. In each destination, place the checkpoint files directly in the named directory.

| Checkpoint | Archive | Destination | Used by |
| --- | --- | --- | --- |
| **P0** · Original pretrained ASTROMER 2 MACHO | [`pt_macho_v2_2025.zip`](https://zenodo.org/records/18207945/files/pt_macho_v2_2025.zip?download=1) | `weights/astromer_v2/macho/` | 04, 05, and 06 by default, plus 07 with `VARIANT = "P0"` |
| **M0** · This fork's fine-tuned conventional-attention baseline | [`astromer2-M0-v1.zip`](https://zenodo.org/records/24986593/files/astromer2-M0-v1.zip?download=1) | `my-notebooks/weights/finetuned/M0/` | 07 with `VARIANT = "M0"` (default) |

If the ZIPs are in your Downloads folder, run these commands from the checkout root. The M0 ZIP already contains an `M0/` directory, so extract it into `finetuned/`.

```bash
mkdir -p weights/astromer_v2/macho my-notebooks/weights/finetuned
unzip -n "$HOME/Downloads/pt_macho_v2_2025.zip" -d weights/astromer_v2/macho
unzip -n "$HOME/Downloads/astromer2-M0-v1.zip" -d my-notebooks/weights/finetuned
```

The loader expects `config.toml`, `weights.index`, and every `weights.data-*` shard in the same checkpoint directory. Keep the TensorFlow `checkpoint` file alongside them. Run 05 to produce M0 yourself, or download M0 to skip fine-tuning. P0 is needed when a notebook loads the original model.

## Run the notebooks

Start Jupyter from `my-notebooks/` so relative paths resolve consistently.

```bash
cd my-notebooks
../.venv-astromer/bin/jupyter notebook
```

| Notebook | Kernel | Inputs and outputs |
| --- | --- | --- |
| [01 · Simulator](my-notebooks/01_simulator.ipynb) | Simulation | Runs in memory and checks the analytical posterior. |
| [02 · Dataset generation](my-notebooks/02_dataset_generation.ipynb) | Simulation | Generates six source splits in `my-notebooks/data/synthetic/`. |
| [03 · ASTROMER integration](my-notebooks/03_astromer_integration.ipynb) | TensorFlow | Uses the `debug.npz` from 02 to check the ASTROMER data loader. |
| [04 · Pretrained model](my-notebooks/04_pretrained_model.ipynb) | TensorFlow | Uses `debug.npz` and P0 to demonstrate checkpoint loading and a weight update and reset. |
| [05 · Fine-tuning](my-notebooks/05_finetuning.ipynb) | TensorFlow | Uses P0 and `finetune_train.npz` and `finetune_val.npz` from 02 to produce M0. |
| [06 · Representation extraction](my-notebooks/06_representation_extraction.ipynb) | TensorFlow | Uses `debug.npz` and P0 to export a standalone debug representation file. |
| [07 · NPE dataset export](my-notebooks/07_npe_dataset.ipynb) | TensorFlow | Uses the selected checkpoint and `debug.npz`, `npe_train.npz`, `npe_val.npz`, and `test.npz` from 02. Writes representations under `representations/periodic_v1/<VARIANT>/`. |
| [08 · Gamma aggregation and NPE](my-notebooks/08_gamma_training.ipynb) | NPE | Reads the train and validation **representation exports** from 07. Saves model and metrics under `weights/npe/periodic_v1/<VARIANT>/gaussian/`. |

For the default M0 run, use **02 → 05 → 07 → 08** when training M0 locally, or **02 → 07 → 08** when using the downloaded M0 checkpoint. Use the same `VARIANT` in 07 and 08. Set `DEBUG = False` in 07 for full-split exports and in 08 for full training.

Each clone normally generates its own synthetic `.npz` files with 02 and its representation `.npz` files with 07. The source splits use fixed seeds. Git ignores datasets, representations, and checkpoint directories. If you receive saved copies, put them in the same paths to skip generation or extraction. See the [notebook guide](my-notebooks/README.md) for split counts and additional details.

## Cite the checkpoints

- **P0** is the authors' original MACHO checkpoint. Cite the upstream work when using it. [ASTROMER 2 paper](https://arxiv.org/abs/2502.02717) · [Original weights DOI](https://doi.org/10.5281/zenodo.18207945)
- **M0** is this fork's conventional-attention baseline fine-tuned on simulated periodic light curves. [Fine-tuned weights DOI](https://doi.org/10.5281/zenodo.24986593)

See the [contribution guide](CONTRIBUTING.md) for project responsibilities and integration conventions.
