#!/usr/bin/env python3
"""
Project: Small, Robust LLM Judges for Health Chatbots (CS 6120 NLP, Fall 2026)
Group members: Aneesh Sai Kolukuluri, Aly Mahmoud, Siddharth Mehta, Michael O'Bannon

How to load the dataset.

Returns train/val/test as three separate frames. 
Row counts are checked against the split file, so a stale
parquet or splits built from a different seed fail loudly here.

    train, val, test = load_split("standard")
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
PARQUET = DATA_DIR / "processed" / "meta_eval.parquet"
SPLIT_DIR = DATA_DIR / "splits"


def load_dataset(path: Path = PARQUET) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run:\n"
            "    python data/download.py\n"
            "    python data/build_dataset.py"
        )
    return pd.read_parquet(path)


def load_split(
    name: str = "standard",
    path: Path = PARQUET,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train, val, test) for a split definition, verified against its counts."""
    spec_path = SPLIT_DIR / f"{name}.json"
    if not spec_path.exists():
        raise FileNotFoundError(f"{spec_path} not found. Run python data/build_splits.py")
    spec = json.loads(spec_path.read_text())

    splits, counts = spec["splits"], spec["counts"]

    df = load_dataset(path)
    out = []
    for part in ("train", "val", "test"):
        ids = set(splits[part])
        frame = df[df.prompt_id.isin(ids)].reset_index(drop=True)
        expected = counts[part]
        if len(frame) != expected["rows"]:
            raise ValueError(
                f"{name}/{part}: parquet has {len(frame):,} rows but the split file "
                f"expects {expected['rows']:,}. The parquet is stale or the splits "
                f"were rebuilt -- regenerate both."
            )
        out.append(frame)

    train, val, test = out
    assert not (set(train.prompt_id) & set(test.prompt_id)), "train/test leakage"
    return train, val, test

train, val, test = load_split("standard")