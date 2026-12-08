"""Rescore saved test-split predictions without rerunning any model.

Project: Small, Robust LLM Judges for Health Chatbots (CS 6120 NLP, Fall 2026)
Group members: Aneesh Sai Kolukuluri, Aly Mahmoud, Siddharth Mehta, Michael O'Bannon

Reads one or more prediction parquet files (columns completion_id, criterion,
p_met), lines them up with the 4,438 test rows, and prints the distinct and mean
p_met, the share predicted met, and the macro-F1 report against the physicians
(overall, per theme, per axis) from eval/metrics.py.

Usage:
  python score_preds.py results/preds_qwen3-8b_fewshot.parquet [more files]
Redirect the output to a file to keep it, for example > scores.txt.

Output: printed report only; no files are written.

Pipeline position: final scoring step, run after the judges (open_judges/open_judge.py,
API Judge/api_judge.py) have written their preds_*.parquet files. No GPU needed.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "open_judges"))


# Matches the predictions to the test rows by completion_id and criterion and returns p_met in test order; errors if any row is missing.
def align(frame, preds):
    keys = ["completion_id", "criterion"]
    merged = frame[keys].astype(str).merge(preds[keys + ["p_met"]], on=keys, how="left")
    if len(merged) != len(frame) or merged["p_met"].isna().any():
        raise ValueError("predictions do not line up with the test rows")
    return merged["p_met"].tolist()


# Scores one predictions parquet and prints the p_met summary and macro-F1 report against the physicians.
def main(path):
    import open_judge as oj
    from eval.metrics import evaluate, format_report

    frame = oj.load_split_frame("standard", "test")
    preds = pd.read_parquet(path)
    p = align(frame, preds)
    print(path)
    print(f"distinct p_met values: {preds['p_met'].nunique()} | mean p_met: {sum(p)/len(p):.3f}"
          f" | share predicted met: {sum(v >= 0.5 for v in p)/len(p):.3f}")
    print(format_report(evaluate(frame, p)))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        main(arg)
