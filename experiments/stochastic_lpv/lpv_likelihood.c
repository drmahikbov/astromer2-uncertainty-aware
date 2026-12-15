/* Linear-time Gaussian likelihood for the two damped oscillators and OU noise.
 * For i > j, the covariance equals u_i' diag(exp(-rate*(t_i-t_j))) v_j.
 * S and f are the accumulated corrections to the variance and mean from
 * conditioning on observations before i. Only the lower triangle of S is used.
 */
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

enum { RANK = 5 };

int lpv_log_likelihood(const double *curve, size_t n, const double *periods,
                       size_t n_periods, const double *cycles, size_t n_cycles,
                       const double *config, double *output) {
    const double two_pi = 2.0 * acos(-1.0);
    const double baseline = config[0];
    const double primary = config[1] * config[1];
    const double secondary = config[2] * config[2];
    const double period_ratio = config[3], coherence_ratio = config[4];
    const double background = config[5] * config[5], background_tau = config[6];
    const double marginal = primary + secondary + background;
    double (*basis)[RANK] = malloc(n * sizeof(*basis));
    if (!basis) return 1;

    for (size_t p = 0; p < n_periods; ++p) {
        const double omega = two_pi / periods[p];
        for (size_t i = 0; i < n; ++i) {
            const double phase = omega * (curve[3*i] - curve[0]);
            basis[i][0] = cos(phase);
            basis[i][1] = sin(phase);
            basis[i][2] = cos(phase / period_ratio);
            basis[i][3] = sin(phase / period_ratio);
            basis[i][4] = 1.0;
        }

        for (size_t c = 0; c < n_cycles; ++c) {
            const double tau = periods[p] * cycles[c];
            const double b1 = primary / (omega * tau);
            const double b2 = secondary * period_ratio / (omega * tau * coherence_ratio);
            double S[RANK][RANK] = {{0.0}};
            double f[RANK] = {0.0};
            double score = n * log(two_pi);

            for (size_t i = 0; i < n; ++i) {
                const double *u = basis[i];
                double correction[RANK] = {0.0};
                for (int j = 0; j < RANK; ++j) {
                    correction[j] += S[j][j] * u[j];
                    for (int k = 0; k < j; ++k) {
                        correction[j] += S[j][k] * u[k];
                        correction[k] += S[j][k] * u[j];
                    }
                }
                const double sigma = curve[3*i+2];
                double variance = marginal + sigma * sigma;
                double residual = curve[3*i+1] - baseline;
                for (int j = 0; j < RANK; ++j) {
                    variance -= u[j] * correction[j];
                    residual -= u[j] * f[j];
                }
                if (!(variance > 0.0)) {
                    free(basis);
                    return 2;
                }
                const double inverse = 1.0 / variance;
                score += log(variance) + residual * residual * inverse;
                if (i + 1 == n) break;
                const double gap = curve[3*(i+1)] - curve[3*i];
                const double rho1 = exp(-gap / tau);
                const double rho2 = exp(-gap / (tau * coherence_ratio));
                const double decay[RANK] = {rho1, rho1, rho2, rho2, exp(-gap / background_tau)};
                const double v[RANK] = {
                    primary * u[0] - b1 * u[1], primary * u[1] + b1 * u[0],
                    secondary * u[2] - b2 * u[3], secondary * u[3] + b2 * u[2],
                    background
                };
                for (int j = 0; j < RANK; ++j) {
                    const double gain = (v[j] - correction[j]) * inverse;
                    f[j] = decay[j] * (f[j] + gain * residual);
                    for (int k = 0; k <= j; ++k) {
                        S[j][k] = decay[j] * decay[k] * (S[j][k] + gain * (v[k] - correction[k]));
                    }
                }
            }
            output[p*n_cycles+c] = -0.5 * score;
        }
    }
    free(basis);
    return 0;
}
