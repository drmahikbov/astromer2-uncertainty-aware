"""Fine-tune the same periodic Hybrid with fixed and trainable covariance."""

import argparse
import copy
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from experiments.evidence_npe.evaluate import BASELINE_REP, BASELINE_WEIGHTS, RAW, ROOT
from experiments.evidence_npe.run import (
    BATCH_SIZE, CLIP_NORM, PATIENCE, SEED, SELECTION_SIZE, restore, save_checkpoint,
)
from lightcurve_npe.posterior.datasets import load_structured_split
from lightcurve_npe.posterior.hybrid import HybridGaussianNPE
from lightcurve_npe.posterior.structured import StructuredGaussianNPE

STRUCTURED = BASELINE_WEIGHTS / "structured_mean_fusion_rms_precision/seed_42_epochs_100/model.pt"
BOUNDED = BASELINE_WEIGHTS / "evidence_radius_bounded/smoke/model.pt"
RUN = Path("hybrid_finetune") / "bounded_epoch2"
OUTPUT = ROOT / "results/periodic_v1/M0" / RUN
WEIGHTS = BASELINE_WEIGHTS / RUN
PROTOCOL = dict(epochs=30, lr=1e-4, batch_size=BATCH_SIZE, seed=SEED, clip_norm=CLIP_NORM,
                patience=PATIENCE, validation_samples=SELECTION_SIZE, scheduler_patience=3)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def starting_model():
    info = torch.load(STRUCTURED, weights_only=True, map_location="cpu")
    structured = StructuredGaussianNPE(**info["model_config"])
    structured.load_state_dict(info["model_state_dict"])
    bounded, checkpoint = restore(BOUNDED, "cpu")
    if (info["architecture"] != "mean_fusion_rms_precision"
            or checkpoint["architecture"] != "RadiusBoundedEvidenceGaussianNPE"
            or checkpoint["best_epoch"] != 2 or info["validation_samples"] != SELECTION_SIZE
            or checkpoint["protocol"]["validation_samples"] != SELECTION_SIZE):
        raise ValueError("Expected the notebook 13 Hybrid and the same selection split.")
    return HybridGaussianNPE(structured, bounded, joint=False).eval(), info, checkpoint


def load_split(name, info, source):
    pooled, raw = BASELINE_REP / f"npe_{name}.npz", RAW / f"npe_{name}.npz"
    split = load_structured_split(pooled, raw)
    if (split.encoder_signature != info["encoder_sha256"]
            or split.encoder_signature != source["checkpoint_sha256"]
            or sha256(raw) != source["source_sha256"]):
        raise ValueError(f"Hybrid and {name} data provenance disagree.")
    with np.load(pooled) as export:
        order = np.argsort(export["curve_index"])
    # Keep both indices and selection rows in original simulator order.
    if not np.array_equal(order, np.arange(len(order))):
        if name == "val":
            np.testing.assert_array_equal(np.sort(order[:SELECTION_SIZE]), np.arange(SELECTION_SIZE))
        for tensor in (split.curves, split.theta, split.metadata, split.representations):
            tensor.copy_(tensor[order])
    split.metadata.sub_(info["metadata_mean"]).div_(info["metadata_std"])
    return split


def predict(model, split, rows):
    return model(split.representations[rows], split.metadata[rows], curves=split.curves[rows])


def loss(model, split, rows):
    return -predict(model, split, rows).log_prob(split.theta[rows]).mean()


@torch.no_grad()
def selection_nll(model, val):
    model.eval()
    result = loss(model, val, slice(SELECTION_SIZE)).item()
    if not math.isfinite(result):
        raise FloatingPointError("Nonfinite selection NLL")
    return result


@torch.no_grad()
def check_start(model, val):
    # Compare only the two model outputs; analytical posteriors are for evaluation.
    path = ROOT / "results/periodic_v1/M0/evidence_radius_bounded/smoke/posteriors.npz"
    if not path.exists():
        print("Notebook 13 predictions unavailable for cross-check. Using both source checkpoints.")
        return
    with np.load(path) as saved:
        positions = saved["curve_index"]
        initial = predict(model, val, positions)
        torch.testing.assert_close(initial.mean.double(), torch.from_numpy(saved["Structured_mean"]),
                                   rtol=1e-5, atol=1e-6)
        factor = initial.scale_tril.double()
        torch.testing.assert_close(factor @ factor.mT,
                                   torch.from_numpy(saved["Radius-bounded Evidence_covariance"]),
                                   rtol=1e-6, atol=1e-12)
    print(f"Verified the starting Hybrid on {len(positions)} notebook 13 curves.", flush=True)


def fit(initial, train, val, joint, sources):
    mode = "joint" if joint else "frozen"
    model = HybridGaussianNPE(copy.deepcopy(initial.structured), copy.deepcopy(initial.bounded),
                              joint=joint)
    path = WEIGHTS / mode / "model.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    start = selection_nll(model, val)
    print(f"{mode} initial validation NLL {start:.6f}", flush=True)
    if not path.exists():
        torch.manual_seed(SEED)
        rng = torch.Generator().manual_seed(SEED)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=PROTOCOL["lr"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, patience=PROTOCOL["scheduler_patience"], factor=0.5, threshold=0.0
        )
        scheduler.step(start)
        best_score, best_epoch = start, 0
        best_state = copy.deepcopy(model.state_dict())
        history = []
        for epoch in range(1, PROTOCOL["epochs"] + 1):
            model.train()
            total = 0.
            lr = opt.param_groups[0]["lr"]
            for rows in torch.randperm(len(train.theta), generator=rng).split(BATCH_SIZE):
                opt.zero_grad(set_to_none=True)
                nll = loss(model, train, rows)
                if not torch.isfinite(nll):
                    raise FloatingPointError("Nonfinite training NLL")
                nll.backward()
                torch.nn.utils.clip_grad_norm_(params, CLIP_NORM, error_if_nonfinite=True)
                opt.step()
                total += nll.item() * len(rows)
            score = selection_nll(model, val)
            train_nll = total / len(train.theta)
            history.append(dict(epoch=epoch, train_nll=train_nll, val_nll=score, lr=lr))
            print(f"{mode} {epoch:02d}  train {train_nll:.5f}  val {score:.5f}  lr {lr:g}", flush=True)
            scheduler.step(score)
            if score < best_score:
                best_score, best_epoch = score, epoch
                best_state = copy.deepcopy(model.state_dict())
            if epoch - best_epoch >= PATIENCE:
                break
        save_checkpoint(dict(model_state_dict=best_state, best_epoch=best_epoch,
                             best_val_nll=best_score, initial_val_nll=start, history=history,
                             protocol=PROTOCOL, sources=sources, joint=joint), path)

    selected = torch.load(path, map_location="cpu", weights_only=True)
    if (selected["protocol"] != PROTOCOL or selected["sources"] != sources
            or selected["joint"] != joint):
        raise ValueError(f"Different checkpoint configuration at {path}")
    model.load_state_dict(selected["model_state_dict"])
    torch.testing.assert_close(selection_nll(model, val), selected["best_val_nll"], rtol=1e-5, atol=1e-6)
    print(f"{mode} selected epoch {selected['best_epoch']}", flush=True)
    return model, {k: selected[k] for k in ("best_epoch", "best_val_nll", "initial_val_nll", "history")}


def run(train_only=False):
    initial, info, bounded = starting_model()
    train, val = [load_split(name, info, src)
                  for name, src in zip(("train", "val"), bounded["sources"])]
    if (len(train.theta), len(val.theta)) != (50_000, 5_000):
        raise ValueError("Expected the full original periodic splits.")
    check_start(initial, val)
    sources = dict(structured=sha256(STRUCTURED), bounded=sha256(BOUNDED),
                   raw=[s["source_sha256"] for s in bounded["sources"]],
                   encoder=info["encoder_sha256"])
    models = {"hybrid": initial}
    runs = {}
    for mode in ("frozen", "joint"):
        models[mode], runs[mode] = fit(initial, train, val, mode == "joint", sources)
    if not train_only:
        from .evaluate import evaluate
        evaluate(models, val, OUTPUT, runs, PROTOCOL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.train_only)
