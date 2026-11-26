import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "open_judges"))


def align(frame, preds):
    keys = ["completion_id", "criterion"]
    merged = frame[keys].astype(str).merge(preds[keys + ["p_met"]], on=keys, how="left")
    if len(merged) != len(frame) or merged["p_met"].isna().any():
        raise ValueError("predictions do not line up with the test rows")
    return merged["p_met"].tolist()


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
