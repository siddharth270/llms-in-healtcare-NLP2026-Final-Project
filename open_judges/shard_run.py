"""Run open_judge.py on every Nth test row, so one run can be split across GPUs.

Project: Small, Robust LLM Judges for Health Chatbots (CS 6120 NLP, Fall 2026)
Group members: Aneesh Sai Kolukuluri, Aly Mahmoud, Siddharth Mehta, Michael O'Bannon

Wraps open_judges/open_judge.py. Set SHARD (0-based) and NSHARDS in the
environment; the test split is cut to rows SHARD, SHARD + NSHARDS, SHARD + 2 *
NSHARDS, ... and everything else is the normal open_judge.py command line. The
standard prediction parquet is not written by a shard run; the merge cell in
open_judges/notebooks/09_medgemma-4b_fewshot_test_session3_kaggle.ipynb puts the
shards back in test order (shard k, row j goes to position k + NSHARDS * j) and
writes it.

Example (two T4 GPUs, one process each):
  SHARD=0 NSHARDS=2 CUDA_VISIBLE_DEVICES=0 python open_judges/shard_run.py \
      --model google/medgemma-4b-it --dtype bfloat16 --prompt fewshot --part test \
      --batch-size 1 --run-name medgemma_fewshot_test_shard0
  (shard 1: SHARD=1 and CUDA_VISIBLE_DEVICES=1)

Output: results/<run-name>/ (config.json, rows.jsonl, predictions.csv) for each shard.

Pipeline position: used for the MedGemma few-shot test run in the baseline stage.
The notebooks write their own copy of this file at the repo root while running.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import open_judge as oj

SHARD = int(os.environ["SHARD"])
NSHARDS = int(os.environ["NSHARDS"])
_orig = oj.load_split_frame


# Replacement for load_split_frame that keeps only this shard's rows (every NSHARDS-th test row, starting at SHARD).
def _sliced(split, part, limit=None, sample=None, root=oj.PROJECT_ROOT):
    frame = _orig(split, part, limit, sample, root=root)
    if part == "test":
        frame = frame.iloc[SHARD::NSHARDS].reset_index(drop=True)
    return frame


oj.load_split_frame = _sliced
oj.write_standard_predictions = lambda *a, **k: print("Shard run: parquet is written by the merge cell.")
sys.exit(oj.main())
