# Part IV results and figure sources

Part IV occupies slides 21–31 in TIM’s deck. The four backup slides are in `part4-appendix.md`, separate from the main presentation. Slide numbers below are relative to Part IV.

## Evaluation

The full-scale comparisons use the same **4,744 validation curves** from `my-notebooks/data/synthetic/npe_val.npz` in the astromer2 repository. Rows 0–255 selected checkpoints. Rows 256–4,999 supplied the reported scores. The final test set was left untouched.

RMSE compares the estimated and exact means across both coefficients. The radius ratio is the fourth root of the covariance determinant ratio, calculated per curve before taking the median. Forward KL averages the divergence from exact to estimated posteriors in nats. Coverage counts generating pairs inside the estimated 90% ellipses.

## Saved results

**Felicitas’s Gaussian MLP** on slide 5 follows her branch `origin/felicitas-main` at `e015ae7`, specifically the first training run in `my-notebooks/08_gamma_training.ipynb` and `lightcurve_npe/posterior/npe.py`. She uses the phase of the mean time and two 256-unit hidden layers. Her validation results cover all 5,000 curves, including the selection data. The separate M0 comparison fit uses standardised time and magnitude means, two 128-unit layers and the held-out evaluation protocol above.

The JSON and posterior array paths below start at [results/periodic_v1/M0/](../../results/periodic_v1/M0/). [Notebooks 11–14](../../my-notebooks/) document the model definitions and experimental protocols.

| Comparison | Saved source | Selected fit or finding |
| --- | --- | --- |
| M0 Gaussian, STRUCTURED, Evidence, precision-factorised, radius-bounded Evidence | `precision_factorized/full/metrics.json` under each model’s `overall` key | Selected epochs 73, 66, 22, 45 and 67 |
| HYBRID with full covariance | `evidence_radius_bounded/full/hybrid/metrics.json` | STRUCTURED mean from epoch 66 and bounded covariance from epoch 67 |
| HYBRID starting point and both updates | `hybrid_finetune/bounded_epoch2/metrics.json` | Keys `hybrid`, `frozen` and `joint`. The updates selected epochs 4 and 30. |
| STRUCTURED calibration | `my-notebooks/12_structured_npe.ipynb` in the repository, outputs 8–11 | Shrink-only calibration left the radius unchanged. A radius penalty reduced the median ratio from 4.42 to 3.56. |

The fine-tuning experiment on slide 11 starts with a covariance fitted on 512 stars for two epochs. Both fine-tunes used 50,000 training stars. The starting model and both updates use the full evaluation split. The 64-curve smoke-test scores from notebooks 13 and 14 are excluded.

## Plots and checks

`part4-posteriors.json` contains unrounded values from `evidence_radius_bounded/full/posteriors.npz`. `PosteriorPanels.vue` transforms the unit circle by the covariance Cholesky factor times √(−2 log 0.1) and adds the mean.

The SVGs on slides 5, 7, 8 and 10 embed LaTeX labels as vector paths in Computer Modern. Slide 5 preserves the contour paths from the source PDFs. The comparison notebook on slide 6 uses Matplotlib with LaTeX when available and falls back to Computer Modern with MathText. The live charts in `PosteriorPanels.vue` use the corresponding KaTeX fonts bundled with Slidev.

- Slide 5 uses all ten original contour plots in `contour_plots/` from `origin/felicitas-main` at `481e64f`. Each PDF was converted to a vector SVG in [part4-plots/](./part4-plots/) with the same base filename. The slide opens on **Architecture**. The first click shows **M0** and the second shows **M1**. Clicking the tabs jumps directly to those steps. The input selection stays active across views. **Compare all** overlays the four input combinations for the selected encoder. These figures show 68% and 95% regions in centred-time coordinates. Their per-example scores are separate from the held-out summary table.
- Slide 6 summarises the comparison from the [executed comparison notebook](./part4-plots/structured-comparison.ipynb). It runs M0 (`gaussian/seed_42/model.pt`, epoch 73) and STRUCTURED (`structured_mean_fusion_rms_precision/seed_42_epochs_100/model.pt`, epoch 66) on all 4,744 held-out curves and recomputes each analytical posterior from the raw observations with `PeriodicSimulator.reference_posterior`. The learned means and covariances matched the saved full-run arrays exactly. The largest absolute difference for the analytical quantities was below 3 × 10⁻¹⁵.
- On slide 10, **By noise** uses Notebook 11’s 10th, 50th and 90th percentile positions for mean measurement uncertainty. Stars 511, 1338 and 579 have mean errors of 0.079, 0.270 and 0.875 mag. All contours enclose 90% probability. **Best 10** and **Worst 10** follow Notebook 12’s ranking by forward KL from the analytical posterior to STRUCTURED and report each star’s KL for both fits.
- Slides 7 and 10 use the [RADIUS RATIO and HYBRID plot script](./part4-plots/radius_hybrid.py) with the full saved arrays from `evidence_radius_bounded/full` and `hybrid_finetune/bounded_epoch2`. Run the script with NumPy, Matplotlib and the LaTeX setup from the slide 6 notebook to regenerate the SVGs. The exported plots contain embedded glyphs and need no TeX installation to present.
- Slide 7 compares the STRUCTURED and analytical 90% ellipses for star 1338 at a shared centre.
- Slide 8 shows the [two six-panel figures from Notebook 13](./part4-plots/notebook13/best10.py) in a separate comparison. Both retain columns 1–3 of the original two-row grids, showing ranks 1–3 and 6–8 from each end of the STRUCTURED forward KL ranking. The 64-curve pilot uses the two-epoch RADIUS checkpoint. It is excluded from the full-run comparison table. Use `python best10.py --six-only` from the script directory with NumPy, Matplotlib and LaTeX to rebuild these figures.
- Slide 9 uses the two independent branches from `lightcurve_npe/posterior/hybrid.py`. Slide 10 shows joint fine-tuning at epoch 30 with the two-epoch covariance initialisation. Its mean KL of 14.182 nats is below the frozen run’s 39.023 at epoch 4. It has the lowest mean RMSE of the four displayed models, but its 90% regions cover only 45.8% of true pairs.
- Slide 11 follows `experiments/evidence_npe/hybrid.py` on star 337. All three panels share axes, reference and truth. With bounded Evidence’s covariance fixed, replacing its jointly trained mean by the STRUCTURED mean reduces mean forward KL from 2,753.076 to 18.123 nats. STRUCTURED alone scores 3.099. The subsequent joint fine-tuning experiment starts from a different covariance and reaches 14.182 nats.
- The flow alternatives on slide 4 are untested.

All four metrics for each model were checked against aligned predictions, including inference from the [saved checkpoints](../../weights/npe/periodic_v1/M0/) at `gaussian/seed_42/model.pt` and `precision_factorized/full/model.pt`. M0 reproduced a mean KL of 2.926, median area ratio of 13.344, median radius ratio of 3.653 and 88.2% coverage. No model was retrained.

STRUCTURED and HYBRID use raw observations alongside frozen features, so their mean accuracy cannot establish that the frozen features alone suffice.

The main and backup decks built successfully. Browser checks covered all 28 Slidev presentation states across the 11 Part IV slides, the ten plots on slide 5 and the comparison tabs on slides 8 and 10.
