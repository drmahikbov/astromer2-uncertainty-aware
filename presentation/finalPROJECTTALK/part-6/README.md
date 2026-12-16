# Part V · Uncertainty-Aware Time-Series Forecasting

The main slides run from 36 to 42. Use the right arrow to advance the derivation on slide 37, the benchmark on slide 39 and the sampler diagnostic on slide 40. Slide 43 opens the appendix. The proof of sufficiency spans slides 51–52. Slides 55–57 show the posterior with one, two and three free parameters.

## Data and figures

The main experiment is `h7_std1_v20_n8192`. A two-layer, single-head encoder with model dimension 64 predicts seven clean targets from 30 noisy readings. The main comparison pairs ten seeds at each of ten noise variances from 0 to 18/19. Each level has 1,638 test histories.

| Slide | Source and calculation |
|---|---|
| 37–38 | Test window 6111 in sigma_007.npz at variance 14/19. Trapezoidal integration over 12,001 frequency nodes gives the three posterior quantiles and the mean forecast. The forecast matches the saved Bayes forecast. |
| 39, left | The excess_risk entries in the main results.json files measure mean squared deviation from the Bayes forecast. The plot compares Standard with Oracle UAA, which uses 128 evaluation draws. |
| 39, right | The grid rows of results/patchtst/followup_20261203/report/tables/sine_scores.csv reproduce panel A of the follow-up study. This experiment uses fresh data from the same sine process and the same transformer configuration, at variance one. Each K uses a separate fit. Horizontal lines show Standard and the numerically integrated posterior-mean input. K = 4, 32 and 128 use five seeds and the other settings use three. Both panels have pointwise 95% Student t intervals across training seeds. |
| 40 | For each of 128 fixed validation histories, take the square root of 30 times the stored transport cost per timestamp. Average the distances and validation excess MSE within each run separately. Plot medians and quartiles across all runs at the six shared checkpoints. The last shared epoch is 20. |
| 41 | Figure 1 of *Uncertainty Is All You Need*, in raw MSE units. Its estimator subtracts the Bayes forecast’s empirical test MSE from each model’s empirical test MSE. Both that estimator and the one on slide 39 target the same population excess risk. Multiply the means and pointwise 90% confidence limits in results/patchtst/paper_20261205/report/figure-1.csv by 0.5. |
| 42 | The vector figure reproduces Figure 2 of the report. |
| 55–57 | All use the same 30 measurements from test window 1823 in sigma_009.npz at variance 18/19. Only the frequency varies in the original model. The additional independent priors are uniform on [0, 2] for amplitude and [−π, π) for phase. These are illustrative extensions of the model. The 3D level set is at 30% of maximum joint density. |
| 58 | Conditional UAA, validation window 7764, seed 5 at variance 10/19. The four plots use the original sampler comparison data in figures/sampler.json. The two histories use different vertical scales. |

The main runs are under results/noisy_sine_forecasting/h7_std1_v20_n8192/main. The report script in theory/notes/paper_dec05/analyze.py selects rows in visualization/plots/patchtst/paper/sine_forecasts.csv. Standard, Conditional UAA and Oracle UAA come from the archive. Auxiliary UAA comes from the transfer runs.

## Regenerate the figures

Slidev reads bundled data and figures. To regenerate them from the original repository, run these commands from the repository root with NumPy, SciPy and Matplotlib installed.

~~~sh
python3 presentation/finalPROJECTTALK/part-6/figures/prepare.py
python3 presentation/finalPROJECTTALK/part-6/figures/modes.py
python3 presentation/finalPROJECTTALK/part-6/figures/modes3d.py
~~~
