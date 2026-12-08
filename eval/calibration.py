"""
ECE - Expected Calibration Error
This script computes the ECE for the encoder predictions on the test split, and generates a reliability diagram.

Project: Small, Robust LLM Judges for Health Chatbots (CS 6120 NLP, Fall 2026)
Group members: Aneesh Sai Kolukuluri, Aly Mahmoud, Siddharth Mehta, Michael O'Bannon

Usage:
python -m eval.calibration

Pipeline Position: This script reads the results/encoder/preds_encoder_full_*.parquet, then pronts the ECE per run (10 and 15 bins) and the mean ± sd per target.
It saves the results/encoder/figures/reliability.png reliability diagram for seed 1 of each target.
The ECE is computed by binning the predicted probabilities and comparing the mean predicted probability to the mean true label in each bin. The reliability diagram plots 
the mean predicted probability against the mean true label.

This answers the RQ3.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.load import load_split

RESULTS = Path(__file__).resolve().parents[1] / "results"     # shared baseline predictions
ENCODER_RESULTS = RESULTS / "encoder"                           # encoder predictions, metrics, figures


def reliability_bins(probs, soft_labels, n_bins=10):
   
    """Compute reliability bins for calibration evaluation.

    Args:
        probs: predicted probabilities (1D array)
        soft_labels: true labels (1D array of floats in [0, 1])
        n_bins: number of bins to use
    """

    probs = np.asarray(probs, dtype=float)
    soft_labels = np.asarray(soft_labels, dtype=float)

    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(probs, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    bin_probs = np.zeros(n_bins)
    bin_true = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)

    for i in range(n_bins):
        mask = bin_indices == i
        if np.any(mask):
            bin_probs[i] = probs[mask].mean()
            bin_true[i] = soft_labels[mask].mean()
            bin_counts[i] = mask.sum()

    return bins[:-1], bin_probs, bin_true, bin_counts


def ece(probs, soft_labels, n_bins=10):

    """Compute Expected Calibration Error (ECE).

    Args:
        probs: predicted probabilities (1D array)
        soft_labels: true labels (1D array of floats in [0, 1])
        n_bins: number of bins to use
    """
    _, bin_probs, bin_true, bin_counts = reliability_bins(probs, soft_labels, n_bins)
    ece_value = np.sum(bin_counts / len(probs) * np.abs(bin_probs - bin_true))
    return ece_value



def load_preds(path, test):
   
    """p_met aligned to test's row order, matched on keys rather than trusting file order."""
   
    keys = ["completion_id", "criterion"]
    preds = pd.read_parquet(path)
    merged = test[keys].astype(str).merge(preds[keys + ["p_met"]], on=keys, how="left")
    
    if len(merged) != len(test) or merged.p_met.isna().any():
        raise ValueError(f"{path} does not line up with the test rows")
    
    return merged.p_met.to_numpy()


def main():

    _, _, test = load_split("standard")
    soft = test.soft_label.to_numpy()

    paths = sorted(ENCODER_RESULTS.glob("preds_encoder_full_*_s*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no encoder predictions in {ENCODER_RESULTS}")

    probs = {p.stem.removeprefix("preds_encoder_"): load_preds(p, test) for p in paths}

    # per run, then mean ± sd per target
    print(f"{'run':<16}{'ECE':>8}{'ECE15':>8}")
    by_target = {}
    for run, p in probs.items():
        e10, e15 = ece(p, soft), ece(p, soft, n_bins=15)
        by_target.setdefault(run.split("_")[1], []).append(e10)
        print(f"{run:<16}{e10:>8.4f}{e15:>8.4f}")
    for target, values in by_target.items():
        print(f"{target + ' mean±sd':<16}{np.mean(values):>8.4f} ± {np.std(values, ddof=1):.4f}")

    # bin counts for one run, as a sanity check: they must sum to the test size
    _, _, _, counts = reliability_bins(probs[next(iter(probs))], soft)
    print(f"\nbin counts ({next(iter(probs))}): {counts.astype(int).tolist()}  sum {int(counts.sum())}")

    # reliability diagram: seed 1 of each target
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect calibration")
    
    for run in ("full_hard_s1", "full_soft_s1"):
        if run not in probs:
            continue
        _, bin_p, bin_t, bin_n = reliability_bins(probs[run], soft)
        keep = bin_n > 0                         # empty bins would plot as fake points at (0, 0)
        ax.plot(bin_p[keep], bin_t[keep], marker="o", label=f"{run}  (ECE {ece(probs[run], soft):.3f})")
    
    
    ax.set_xlabel("mean predicted P(met)")
    ax.set_ylabel("physician vote share (fraction met)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Reliability on the test split")
    ax.legend(loc="upper left", fontsize=8)

    out = ENCODER_RESULTS / "figures" / "reliability.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
    