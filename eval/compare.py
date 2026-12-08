"""Paired bootstrap: the soft-label encoder and decoder against every other judge on the test split.

Project: Small, Robust LLM Judges for Health Chatbots (CS 6120 NLP, Fall 2026)
Group members: Aneesh Sai Kolukuluri, Aly Mahmoud, Siddharth Mehta, Michael O'Bannon

Resamples conversations (prompt_id), not rows: each conversation contributes ~8
correlated rows, so a row bootstrap would make the intervals too narrow. Every judge
is scored on the same resample, which is what makes the comparison paired.

Usage:
python -m eval.compare             # 2,000 resamples
python -m eval.compare --n-boot 200

Output: 
results/encoder/compare_bootstrap.csv

Pipeline position: This is the last step. It reads the encoder predictions (results/encoder/),
the decoder predictions (results/decoder/, val threshold from each run's results.json)
and the other judges' results/preds_*.parquet (threshold 0.5).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from data.load import load_split
from eval.calibration import ENCODER_RESULTS, RESULTS, load_preds
from eval.metrics import pairwise_f1_balanced

DECODER_RESULTS = RESULTS / "decoder"


def load_judges(test):
    """(probabilities, thresholds) per judge name."""
    judges, thresholds = {}, {}

    for path in sorted(ENCODER_RESULTS.glob("preds_encoder_full_*_s*.parquet")):
        run = path.stem.removeprefix("preds_encoder_")             # full_soft_s1
        name = "enc_" + run.removeprefix("full_")                  # enc_soft_s1
        judges[name] = load_preds(path, test)
        # the threshold chosen on val, as in predict.py
        thresholds[name] = json.loads((ENCODER_RESULTS / f"metrics_encoder_{run}.json").read_text())["val_threshold"]

    # decoder runs: results/decoder/preds_decoder_gpt2_pretrained_full_soft_run1.parquet,
    # with the val threshold in results/decoder_gpt2_pretrained_full_soft_run1/results.json
    for path in sorted(DECODER_RESULTS.glob("preds_decoder_*.parquet")):
        run_dir = RESULTS / path.stem.removeprefix("preds_")
        name = "dec_" + path.stem.split("_full_")[-1]               # dec_soft_run1
        judges[name] = load_preds(path, test)
        thresholds[name] = round(json.loads((run_dir / "results.json").read_text())["threshold"], 2)

    # other judges' predictions stay at the top of results/ (glob does not descend into subfolders)
    for path in sorted(RESULTS.glob("preds_*.parquet")):
        if path.stem.startswith("preds_encoder_"):
            continue
        name = path.stem.removeprefix("preds_")
        judges[name] = load_preds(path, test)
        thresholds[name] = 0.5                                     # the rule score_preds.py uses

    return judges, thresholds


class FastF1:
    """pairwise_f1_balanced, vectorised: each row counts once per physician vote.

    A row with n_met "met" votes and n_not "not met" votes adds n_met true positives
    when the judge says met, n_not false positives, and so on. Checked against
    eval.metrics before use.
    """

    def __init__(self, binary_labels):
        
        self.n_met = np.array([sum(map(bool, labels)) for labels in binary_labels], dtype=float)
        self.n_not = np.array([len(labels) for labels in binary_labels], dtype=float) - self.n_met

    def __call__(self, decision, idx=None):
       
        d = decision if idx is None else decision[idx]
        met = self.n_met if idx is None else self.n_met[idx]
        neg = self.n_not if idx is None else self.n_not[idx]
        tp, fp = met[d].sum(), neg[d].sum()
        fn, tn = met[~d].sum(), neg[~d].sum()
        f1_met = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
        f1_not = 2 * tn / (2 * tn + fn + fp) if tn + fn + fp else 0.0
        return (f1_met + f1_not) / 2


def main() -> None:
    
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    _, _, test = load_split("standard")
    labels = test.binary_labels.to_numpy()
    judges, thresholds = load_judges(test)
    decisions = {name: judges[name] >= thresholds[name] for name in judges}

    # step 1: full-test scores, and the fast scorer must agree with eval.metrics exactly
    f1 = FastF1(labels)
    observed = {}
    for name in judges:
        slow = pairwise_f1_balanced(judges[name], labels, thresholds[name])["f1_balanced"]
        observed[name] = f1(decisions[name])
        assert abs(slow - observed[name]) < 1e-12, f"fast scorer disagrees for {name}: {slow} vs {observed[name]}"

    ours = [n for n in judges if n.startswith("enc_soft_")]
    others = {o: [n for n in judges if n != o and not n.startswith("enc_soft_")] for o in ours}
    # compare each soft seed with the hard run of the same seed only, not every hard seed
    for o in ours:
        seed = o.removeprefix("enc_soft_")
        others[o] = [n for n in others[o] if not n.startswith("enc_hard_") or n == f"enc_hard_{seed}"]
    # the soft decoder against the other decoder runs and the baselines; the encoder pairs are already above
    for o in [n for n in judges if n.startswith("dec_soft_")]:
        ours.append(o)
        others[o] = [n for n in judges if n != o and not n.startswith("enc_")]

    # step 2: row positions per conversation
    groups = list(test.groupby("prompt_id").indices.values())

    # step 3: one resample per repetition, shared by every judge
    rng = np.random.default_rng(args.seed)
    boot = {name: np.empty(args.n_boot) for name in judges}
    for b in range(args.n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        for name in judges:
            boot[name][b] = f1(decisions[name], idx)

    # step 4: per pair, observed gap and 95% percentile interval of the gap
    rows = []
    for o in ours:
        for other in others[o]:
            diffs = boot[o] - boot[other]
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            rows.append({
                "model": o, "judge": other,
                "model_f1": observed[o], "judge_f1": observed[other],
                "diff": observed[o] - observed[other],
                "ci_lo": lo, "ci_hi": hi,
                "significant": not (lo <= 0 <= hi),
            })
    table = pd.DataFrame(rows)

    print(f"{len(groups):,} conversations, {args.n_boot:,} resamples, judges at threshold: "
          + ", ".join(f"{n} {thresholds[n]:g}" for n in judges))
    for o, part in table.groupby("model", sort=False):
        print(f"\n{o}  (f1_bal {observed[o]:.3f} @ {thresholds[o]:g})")
        print(f"  {'judge':<26}{'f1_bal':>8}{'diff':>9}   {'95% CI':<18}{'sig':>4}")
        for r in part.sort_values("judge_f1", ascending=False).itertuples():
            print(f"  {r.judge:<26}{r.judge_f1:>8.3f}{r.diff:>+9.3f}   [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]  {'yes' if r.significant else 'no':>4}")

    out = ENCODER_RESULTS / "compare_bootstrap.csv"
    table.to_csv(out, index=False)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
