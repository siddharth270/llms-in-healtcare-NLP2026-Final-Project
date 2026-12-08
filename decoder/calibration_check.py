"""
Project: Small, Robust LLM Judges for Health Chatbots (CS 6120 NLP, Fall 2026)
Group members: Aneesh Sai Kolukuluri, Aly Mahmoud, Siddharth Mehta, Michael O'Bannon

Brier score and ECE against the physician vote share (RQ3), computed from the
test predictions that decoder/train.py saved. Definitions copied from
eval/calibration.py (ece, reliability_bins) and encoder/predict.py (brier_vs_soft),
so the numbers are directly comparable with the encoder's. They are re-implemented
here only so the script does not need matplotlib, which eval.calibration imports.
 
Run from the repo root:
    python -m decoder.calibration_check \
        results/decoder_gpt2_pretrained_full_hard_run2 \
        results/decoder_gpt2_pretrained_full_soft_run1
"""
 
from __future__ import annotations
 
import sys
from pathlib import Path
 
import numpy as np
 
from data.load import load_split
 
 
def reliability_bins(probs, soft_labels, n_bins: int = 10):
    """Same binning as eval/calibration.py."""
    probs = np.asarray(probs, dtype=float)
    soft_labels = np.asarray(soft_labels, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(probs, bins) - 1, 0, n_bins - 1)
 
    bin_probs, bin_true, bin_counts = np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins)
    for i in range(n_bins):
        mask = idx == i
        if np.any(mask):
            bin_probs[i] = probs[mask].mean()
            bin_true[i] = soft_labels[mask].mean()
            bin_counts[i] = mask.sum()
    return bin_probs, bin_true, bin_counts
 
 
def ece(probs, soft_labels, n_bins: int = 10) -> float:
    """Expected Calibration Error, as in eval/calibration.py."""
    bin_probs, bin_true, bin_counts = reliability_bins(probs, soft_labels, n_bins)
    return float(np.sum(bin_counts / len(probs) * np.abs(bin_probs - bin_true)))
 
 
def brier_vs_soft(probs, soft_labels) -> float:
    """Same formula as encoder/predict.py."""
    return float(np.mean((np.asarray(probs) - np.asarray(soft_labels)) ** 2))
 
 
def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    _, _, test = load_split("standard")
    soft = test.soft_label.to_numpy()
 
    print(f"{'run':<44}{'ECE':>8}{'ECE15':>8}{'Brier':>9}")
    for arg in sys.argv[1:]:
        run = Path(arg)
        probs = np.load(run / "test_probs.npy")
        if len(probs) != len(test):
            sys.exit(f"{run}: {len(probs)} predictions but the test split has {len(test)} rows")
        print(f"{run.name:<44}{ece(probs, soft):>8.4f}{ece(probs, soft, 15):>8.4f}"
              f"{brier_vs_soft(probs, soft):>9.4f}")
 
 
if __name__ == "__main__":
    main()
 
