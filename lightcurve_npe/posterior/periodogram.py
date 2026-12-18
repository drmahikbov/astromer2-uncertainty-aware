"""Two-harmonic weighted least-squares periodogram features for NPE controls.

For each trial frequency f on a fixed grid, the weighted least-squares fit of
y ~ sin, cos at f and 2f (the harmonic_v1 model, no offset) gives

    dchi2(f) = b^T A^{-1} b,   A = X^T W X,  b = X^T W y,  W = diag(1 / sigma^2).

0.5 * dchi2(f) is the log-likelihood gain of the best fit at f, i.e. the
period profile up to the amplitude prior. Features per curve:

* softmax(0.5 dchi2) over the grid                                  (N_GRID)
* dchi2 / max dchi2                                                  (N_GRID)
* top 3 local maxima, each refined by a bounded 1-D maximisation of dchi2
  (precision ~1e-9 in f): log P, log1p(0.5 dchi2) / 10, softmax mass at the
  grid peak, and log of the curvature width of log P                (4 * N_PEAKS)
* at the best refined frequency: the weighted least-squares amplitudes
  (a1, c1, a2, c2) with times as given (pass t - t_bar for the encoder frame)
  and the log of their standard errors sqrt(diag A^-1)               (8)
* log1p(max 0.5 dchi2) / 10 and log1p(0.5 sum y^2 / sigma^2) / 10    (2)

The amplitudes, their errors and the refined period with its width are close
to the sufficient statistics of the exact posterior on unimodal curves.

Usage (writes representations/<dataset>/<variant>/periodogram_<split>.npz):

    python -m lightcurve_npe.posterior.periodogram harmonic_v1_pilot
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

F_MIN, F_MAX, N_GRID = 0.02, 2.0, 512
N_PEAKS = 3
PEAK_DIM = 4
FREQS = np.linspace(F_MIN, F_MAX, N_GRID)
FEATURE_DIM = 2 * N_GRID + PEAK_DIM * N_PEAKS + 8 + 2


def _normal_equations(t, y, sigma, freqs, ridge=1e-9):
    """t, y, sigma: (B, L); freqs: (K,) or (B, K) -> A (B, K, 4, 4), b (B, K, 4)."""
    w = 1.0 / sigma ** 2
    freqs = np.broadcast_to(freqs, (len(t), np.shape(freqs)[-1]))
    phase = 2 * np.pi * t[:, None, :] * freqs[:, :, None]          # (B, K, L)
    X = np.stack([np.sin(phase), np.cos(phase), np.sin(2 * phase), np.cos(2 * phase)], axis=-1)
    Xw = X * w[:, None, :, None]
    A = np.einsum("bkli,bklj->bkij", Xw, X) + ridge * np.eye(4)
    b = np.einsum("bkli,bl->bki", Xw, y)
    return A, b


def dchi2(t, y, sigma, freqs=FREQS):
    """t, y, sigma: (B, L) -> dchi2 (B, K)."""
    A, b = _normal_equations(t, y, sigma, freqs)
    return np.einsum("bki,bki->bk", b, np.linalg.solve(A, b[..., None])[..., 0])


def _refine(t, y, sigma, f0, df):
    """Maximise dchi2 of one curve in [f0 - df, f0 + df]; returns (f, 0.5 dchi2, log width of log P)."""
    args = (t[None], y[None], sigma[None])
    z = lambda f: 0.5 * dchi2(*args, freqs=np.atleast_1d(f))[0]
    res = minimize_scalar(lambda f: -z(f)[0], bounds=(max(f0 - df, 1e-4), f0 + df), method="bounded",
                          options={"xatol": 1e-10})
    f = float(res.x)
    h = 1e-5 * f
    zz = z(np.array([f - h, f, f + h]))
    curvature = -(zz[0] - 2 * zz[1] + zz[2]) / h ** 2
    width_f = 1.0 / np.sqrt(curvature) if curvature > 0 else df
    return f, float(zz[1]), float(np.clip(np.log(width_f / f), -20.0, 5.0))


def features(t, y, sigma, batch=8):
    """(N, L) arrays -> (N, FEATURE_DIM) float32."""
    out = np.empty((len(t), FEATURE_DIM), dtype=np.float32)
    df = FREQS[1] - FREQS[0]
    for i in range(0, len(t), batch):
        sl = slice(i, i + batch)
        z = 0.5 * dchi2(t[sl], y[sl], sigma[sl])                    # (B, K)
        zmax = z.max(axis=1, keepdims=True)
        p = np.exp(z - zmax)
        p /= p.sum(axis=1, keepdims=True)
        extra = []
        for j, (zi, pi) in enumerate(zip(z, p)):
            tj, yj, sj = t[sl][j], y[sl][j], sigma[sl][j]
            interior = np.flatnonzero((zi[1:-1] >= zi[:-2]) & (zi[1:-1] >= zi[2:])) + 1
            order = interior[np.argsort(-zi[interior])][:N_PEAKS]
            row, best = [], None
            for k in order:
                f, zf, log_width = _refine(tj, yj, sj, FREQS[k], df)
                row += [-np.log(f), np.log1p(max(zf, 0.0)) / 10, pi[k], log_width]
                if best is None or zf > best[1]:
                    best = (f, zf)
            row += [0.0] * PEAK_DIM * (N_PEAKS - len(order))
            f_best = best[0] if best is not None else FREQS[np.argmax(zi)]
            A, b = _normal_equations(tj[None], yj[None], sj[None], np.array([f_best]))
            cov = np.linalg.inv(A[0, 0])
            beta = cov @ b[0, 0]
            row += list(beta) + list(0.5 * np.log(np.diag(cov)))
            extra.append(row)
        total = np.log1p(0.5 * np.sum(y[sl] ** 2 / sigma[sl] ** 2, axis=1)) / 10
        out[sl] = np.concatenate([p, z / np.maximum(zmax, 1e-12), np.asarray(extra),
                                  np.log1p(np.maximum(zmax, 0.0)) / 10, total[:, None]], axis=1)
    return out


def features_from_points(points):
    """points (N, L, 3) = (t - t_bar, y, log sigma) -> (N, FEATURE_DIM)."""
    points = np.asarray(points, dtype=np.float64)
    return features(points[..., 0], points[..., 1], np.exp(points[..., 2]))


def cache_path(root: Path, dataset: str, variant: str, split: str) -> Path:
    return Path(root) / "representations" / dataset / variant / f"periodogram_{split}.npz"


def main(argv=None):
    from lightcurve_npe.simulators.datasets import load_dataset
    import time

    parser = argparse.ArgumentParser(description="Cache periodogram features for notebook 20.")
    parser.add_argument("dataset")
    parser.add_argument("--variant", default="M0")
    parser.add_argument("--splits", nargs="+", default=["npe_train", "npe_val", "test"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args(argv)

    for split in args.splits:
        t0 = time.time()
        curves = np.asarray(load_dataset(args.root / "my-notebooks" / "data" / "synthetic" / args.dataset
                                         / f"{split}.npz")["curves"], dtype=np.float64)
        t = curves[:, :, 0] - curves[:, :, 0].mean(axis=1, keepdims=True)
        feats = features(t, curves[:, :, 1], curves[:, :, 2])
        path = cache_path(args.root, args.dataset, args.variant, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, features=feats, freqs=FREQS)
        print(f"{split}: {feats.shape} -> {path} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
