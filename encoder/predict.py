"""
This script scores the test split with a trained run at its val threshold, and saves the predictions and metrics to the results directory.

Project: Small, Robust LLM Judges for Health Chatbots (CS 6120 NLP, Fall 2026)
Group members: Aneesh Sai Kolukuluri, Aly Mahmoud, Siddharth Mehta, Michael O'Bannon

Usage:
python -m encoder.predict <run_dir> [--batch-size <n>] [--device <cuda|mps|cpu>]

Where <run_dir> is the path to a run directory in checkpoints/encoder.

Pipeline position: This script calls eval/metrics.py and its output is used by eval/calibration.py and eval/compare.py.

Output: results/encoder/preds_encoder_<run>.parquet and metrics_encoder_<run>.json

"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data.load import load_split
from encoder.inputs import encode_frame
from encoder.train import RESULTS_DIR, amp_dtype, check_gpu_supported, pick_device, predict_probs, sync
from eval.metrics import evaluate, format_report


def run_predict(run_dir: Path, batch_size: int = 16, device_name: str | None = None) -> None:
    if not (run_dir / "run.json").exists():
        sys.exit(f"{run_dir}/run.json not found: training has not finished for this run.")
    run = json.loads((run_dir / "run.json").read_text())
    cfg, threshold = run["args"], run["best"]["val_threshold"]

    device = pick_device(device_name)
    check_gpu_supported(device)
    dtype = amp_dtype(device)
    amp = (lambda: torch.autocast("cuda", dtype=dtype)) if dtype else contextlib.nullcontext
    tok = AutoTokenizer.from_pretrained(run_dir / "best")
    model = AutoModelForSequenceClassification.from_pretrained(run_dir / "best").to(device)

    _, _, test = load_split("standard")
    ids = encode_frame(test, tok, cfg["variant"], cfg["max_len"])

    sync(device)
    t0 = time.time()
    probs = predict_probs(model, ids, batch_size, tok.pad_token_id, device, amp)
    sync(device)
    seconds = time.time() - t0

    # same schema as open_judges/open_judge.py write_standard_predictions
    name = run_dir.name
    out = RESULTS_DIR / f"preds_encoder_{name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "completion_id": test.completion_id.astype(str),
        "criterion": test.criterion.astype(str),
        "p_met": probs,
    }).to_parquet(out, index=False)

    metrics = {
        "run": name,
        "val_threshold": threshold,
        "at_0.5": evaluate(test, probs, 0.5)["overall"],
        "at_val_threshold": evaluate(test, probs, threshold),
        # calibration against the physician vote share, for RQ3
        "brier_vs_soft": float(np.mean((probs - test.soft_label.to_numpy()) ** 2)),
        # cost, for RQ4
        "inference": {
            "device": device.type,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "rows": len(ids),
            "seconds": round(seconds, 1),
            "seconds_per_1k": round(1000 * seconds / len(ids), 2),
            "batch_size": batch_size,
        },
    }
    (RESULTS_DIR / f"metrics_encoder_{name}.json").write_text(json.dumps(metrics, indent=2))

    print(f"test @ 0.5:  f1_bal {metrics['at_0.5']['f1_balanced']:.3f}")
    print(f"test @ {threshold} (val):\n{format_report(metrics['at_val_threshold'])}")
    print(f"Brier vs soft label: {metrics['brier_vs_soft']:.4f}   "
          f"{metrics['inference']['seconds_per_1k']}s per 1k rows   -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", choices=("cuda", "mps", "cpu"), default=None)
    args = ap.parse_args()
    run_predict(args.run_dir, args.batch_size, args.device)


if __name__ == "__main__":
    main()
