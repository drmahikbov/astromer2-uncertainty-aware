# Stochastic LPV encoder fine-tuning

Run from the repository root with the existing ASTROMER TensorFlow environment and P0 checkpoint at `weights/astromer_v2/macho`. The generator writes fresh simulations to `my-notebooks/data/synthetic/stochastic_lpv_v1/` and records its configuration and seed.

```sh
python -m experiments.stochastic_lpv.generate --splits encoder_train encoder_val
python -m experiments.stochastic_lpv.finetune M0-STOCHASTIC &
m0_pid=$!
python -m experiments.stochastic_lpv.finetune M1-STOCHASTIC-SIGMA &
m1_pid=$!
wait "$m0_pid"
wait "$m1_pid"
```

Both variants start independently from P0. M0 retains the original encoder and unweighted reconstruction loss. M1 uses the repository's existing uncertainty embedding and enables its normalized inverse-uncertainty reconstruction weights. Each run saves its best validation checkpoint and epoch history under `my-notebooks/weights/finetuned/stochastic_lpv_v1/<variant>/`. Each validation loss is measured under its run's own weighting.

Generate the remaining SBI splits and their validation and test references with the same seed and simulator configuration.

```sh
python -m experiments.stochastic_lpv.generate --splits npe_train npe_val test
```

Export the pooled embeddings, preprocessing metadata and generating labels after
fine-tuning. The validation and test exports also include the exact reference log probabilities.

```sh
python -m experiments.stochastic_lpv.export M0-STOCHASTIC
python -m experiments.stochastic_lpv.export M1-STOCHASTIC-SIGMA
```

Each export goes to `representations/stochastic_lpv_v1/<variant>/<split>.npz`.

Train the pooled categorical baseline and the lag-aware categorical model on each
encoder. Both use the same generating labels and validation NLL checkpoint selection.
The lag-aware model also uses candidate-specific features from measured pairs, time
lags and uncertainties. The two encoders share that feature cache.

```sh
python -m experiments.stochastic_lpv.npe --prepare-lags
for variant in M0-STOCHASTIC M1-STOCHASTIC-SIGMA; do
  python -m experiments.stochastic_lpv.npe --variant "$variant" --method categorical
  python -m experiments.stochastic_lpv.npe --variant "$variant" --method lag_aware
done
```

The NPE checkpoints go to `weights/npe/stochastic_lpv_v1/`. Histories and held-out
predictions go to `results/stochastic_lpv_v1/npe/`. Open
[15 · Stochastic posterior evaluation](../../my-notebooks/15_stochastic_posterior.ipynb)
to reproduce the figures and compare against the exact joint posterior.

## Continuous Gaussian mixtures

Reuse the two frozen stochastic checkpoints above. The simulator draws fresh,
independent values of log period and log coherence in cycles for 50,000 training,
5,000 validation and 5,000 test curves. These splits and their exports live in
separate `stochastic_lpv_continuous_v1` directories. From the repository root,
generate the curves and export the two encoders with the TensorFlow environment.
Skip the export commands when those files already exist.

```sh
python -m experiments.stochastic_lpv.continuous
python -m experiments.stochastic_lpv.export M0-STOCHASTIC --continuous
python -m experiments.stochastic_lpv.export M1-STOCHASTIC-SIGMA --continuous
```

Use the PyTorch environment for the heads. Each run learns four means, mixture
weights and bounded precision matrices by minimizing negative log density at
the generating parameters. Validation NLL selects the checkpoint.

```sh
python -m experiments.stochastic_lpv.mixture M0-STOCHASTIC
python -m experiments.stochastic_lpv.mixture M1-STOCHASTIC-SIGMA
```

Compute the independent numerical reference for evaluation using NumPy, SciPy
and a C99 compiler. The reference calculation checks the fast likelihood against
the simulator's dense Cholesky implementation and checks quadrature refinement.

```sh
python -m experiments.stochastic_lpv.continuous_reference
```

Checkpoints are in `weights/npe/stochastic_lpv_continuous_v1/<variant>/best.pt`.
Open [16 · Continuous stochastic LPV posteriors](../../my-notebooks/16_stochastic_mixture.ipynb)
to score the saved predictions and regenerate the best and worst posterior
overlays in `results/stochastic_lpv_continuous_v1/figures/`.
