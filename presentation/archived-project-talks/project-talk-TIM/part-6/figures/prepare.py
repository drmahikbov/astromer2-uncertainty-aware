"""Regenerate the Slidev charts from the archived noisy-sine runs and Figure 1."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATASET = Path("noisy_sine_forecasting/h7_std1_v20_n8192")
RUNS = ROOT / "results" / DATASET / "main"
REPORT = ROOT / "results/patchtst/paper_20261205/report"
LEVELS = range(10)
SEEDS = range(10)


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def benchmark():
    """Match the Figure 1 cohort, including the additional oracle-input baseline."""
    source = records(ROOT / "visualization/plots/patchtst/paper/sine_forecasts.csv")
    archive = {(int(r["level"]), int(r["seed"]), r["variant"]): r for r in source
               if r["origin"] == "archive"}
    names = {("standard", None): "standard", ("oracle", "input"): "oracle_input",
             ("oracle", "uaa"): "oracle_uaa", ("bayes", None): "bayes",
             ("conditional", "uaa"): "conditional_uaa"}
    spec = None
    mse = {key: [] for key in names.values()}
    excess = {k: [] for k in ("standard", "oracle_input", "oracle_uaa")}
    for level in LEVELS:
        for seed in SEEDS:
            run = RUNS / f"level_{level:02}_seed_{seed:02}"
            result = json.loads((run / "results.json").read_text())
            config = result["comparison"]
            pair = (config["dataset"], config["transformer"])
            if spec is None:
                spec = pair
            assert result["complete"] and pair == spec
            assert config["method_configs"]["conditional_uaa"]["n_candidates"] == 16
            saved = {(r["method"], r["marginalisation"]): r["mse"] for r in result["records"]}
            for row in result["records"]:
                key = names.get((row["method"], row["marginalisation"]))
                if key in excess:
                    # Squared forecast distance to the conditional mean, on test histories.
                    excess[key].append(row["excess_risk"])
            for method, key in names.items():
                actual = saved[method]
                ref = archive[level, seed, "standard" if key == "bayes" else key]
                expected = float(ref["bayes_mse" if key == "bayes" else "mse"])
                assert abs(actual - expected) < 1e-12
                assert abs(float(ref["variance"]) - 2 * level / 19) < 1e-12
                mse[key].append(actual)
    curves = {k: np.reshape(values, (10, 10)).mean(axis=1) for k, values in mse.items()}
    curves["variance"] = np.arange(10) * 2 / 19
    sweep = {name: interval(np.reshape(vals, (10, 10))) for name, vals in excess.items()}
    return curves, sweep


def interval(groups):
    """Pointwise two-sided Student t intervals for independent training seeds."""
    critical = {3: 4.302652730, 5: 2.776445105, 10: 2.262157163}
    mean = np.array([np.mean(g) for g in groups])
    ci = np.array([critical[len(g)] * np.std(g, ddof=1) / np.sqrt(len(g)) for g in groups])
    assert np.all(mean > ci)
    return dict(mean=mean, low=mean-ci, high=mean+ci)


def candidate_sweep():
    """Panel A of the follow-up study. Same signal law, fresh simulation, variance 1."""
    path = ROOT / "results/patchtst/followup_20261203/report/tables/sine_scores.csv"
    grid = [row for row in records(path) if row["stage"] == "grid"]

    def scores(family, position, k=0):
        by_seed = {int(row["seed"]): float(row["excess"]) for row in grid
                   if (row["family"], row["position"], int(row["k"])) == (family, position, k)}
        assert len(by_seed) == (5 if k in (4, 32, 128) else 3)
        return list(by_seed.values())

    counts = [4, 8, 16, 32, 64, 128]
    return dict(k=counts,
                sample_input=interval([scores("oracle", "input", k) for k in counts]),
                oracle_uaa=interval([scores("oracle", "uaa", k) for k in counts]),
                standard=np.mean(scores("standard", "standard")),
                oracle_input=np.mean(scores("mean", "input")))


def figure_one(curves):
    """Express the archived point estimates and 90% intervals in raw MSE units."""
    points = records(REPORT / "figure-1.csv")
    observations = records(REPORT / "figure-1-observations.csv")
    data = {}
    for name, key in [("Standard", "standard"), ("Conditional UAA", "conditional_uaa"),
                      ("Auxiliary UAA", "auxiliary_uaa"), ("Oracle UAA", "oracle_uaa")]:
        rows = [r for r in points if r["model"] == name]
        assert np.allclose([float(r["variance"]) for r in rows], curves["variance"])
        estimates = np.array([[float(r[c]) for r in rows]
                              for c in ("mean_normalized_excess", "lo90", "hi90")])
        raw = [r for r in observations if r["model"] == name]
        assert len(raw) == 100 and all(float(r["power"]) == .5 for r in raw)
        mean, low, high = .5 * estimates
        gap = np.array([float(r["mse"]) - float(r["bayes_mse"]) for r in raw]).reshape(10, 10)
        np.testing.assert_allclose(mean, gap.mean(axis=1))
        if key in curves:
            np.testing.assert_allclose(mean, curves[key] - curves["bayes"])
        data[key] = dict(mean=mean, low=low, high=high)
    return data


def tracking():
    """Average W2 over validation contexts before computing quartiles across runs."""
    runs = []
    for level in LEVELS:
        for seed in SEEDS:
            folder = RUNS / f"level_{level:02}_seed_{seed:02}/sigma_{level:03}"
            with np.load(folder / f"conditional_uaa_seed_{seed}.posterior.npz") as d:
                ids = d["validation_ids"]
                if not runs:
                    reference = ids
                assert len(ids) == 128 and np.array_equal(ids, reference)
                # The stored squared Euclidean transport cost is per timestamp.
                distance = np.sqrt(30 * d["validation_wasserstein_squared"]).mean(axis=1)
                risk = d["validation_excess_risk"].mean(axis=1)
                runs.append(dict(zip(d["epochs"], zip(distance, risk))))
    epochs = sorted(set.intersection(*(set(r) for r in runs)))
    values = np.array([[r[e] for e in epochs] for r in runs])
    low, median, high = np.percentile(values[:, :, 0], [25, 50, 75], axis=0)
    el, em, eh = np.percentile(values[:, :, 1], [25, 50, 75], axis=0)
    return dict(epoch=np.array(epochs), distance=dict(low=low, median=median, high=high),
                excess=dict(low=el, median=em, high=eh))


def example():
    """A held-out history with several well-separated modes in frequency."""
    idx = 6111
    with np.load(ROOT / "data/datasets" / DATASET / "sigma_007.npz") as data:
        y = data["observations"][idx, :30, 0]
        truth = data["frequencies"][idx, 0]
    f = np.linspace(0, 3, 12001)
    sine = np.sin(2 * np.pi * np.arange(37)[:, None] * .1 * f)
    logp = -.5 * ((f - 1.5) ** 2 + np.sum((sine[:30] - y[:, None]) ** 2, axis=0) / (14 / 19))
    pdf = np.exp(logp - logp.max())
    cdf = np.r_[0, np.cumsum((pdf[:-1] + pdf[1:]) / 2)]
    quantiles = np.interp([.05, .5, .95], cdf / cdf[-1], f)
    pdf[[0, -1]] *= .5
    forecast = sine[30:] @ (pdf / pdf.sum())
    with np.load(RUNS / "level_07_seed_00/sigma_007/bayes.npz") as test:
        pos, = np.flatnonzero(test["example_ids"] == idx)
        np.testing.assert_allclose(forecast, test["posterior_mean"][pos], atol=1e-4)
    return dict(observed=y, trueFreq=truth, freqs=quantiles, forecast=forecast)


if __name__ == "__main__":
    curves, sweep = benchmark()
    data = dict(variance=curves["variance"], sweep=sweep, candidates=candidate_sweep(),
                risk=figure_one(curves), tracking=tracking(), example=example())
    text = json.dumps(data, indent=2, default=lambda a: a.round(9).tolist(), allow_nan=False)
    (HERE / "sine.json").write_text(text + "\n")
