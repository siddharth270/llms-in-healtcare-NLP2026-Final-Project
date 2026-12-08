"""

Project: Small, Robust LLM Judges for Health Chatbots (CS 6120 NLP, Fall 2026)
Group members: Aneesh Sai Kolukuluri, Aly Mahmoud, Siddharth Mehta, Michael O'Bannon

Turn the decoder runs' saved test_probs.npy into prediction parquet files.
 
Same format as the other judges: columns completion_id, criterion, p_met
(one row per test row, 4,438 rows). The raw dataset is not in the repo, so the
row keys come from data.load.load_split("standard") if the dataset is built,
otherwise from the encoder parquets (results/encoder/ or results/). The encoder
and decoder both score that test frame in its original order, so rows line up.
 
Usage:
  python -m decoder.make_parquet                     # all results/decoder_*/ runs
  python -m decoder.make_parquet results/decoder_gpt2_pretrained_full_soft_run1
 
Output: results/decoder/preds_<run folder name>.parquet
Score with: python score_preds.py results/decoder/preds_*.parquet
"""
import sys
from pathlib import Path
 
import numpy as np
import pandas as pd
 
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "decoder"
KEYS = ["completion_id", "criterion"]
 
 
def reference_keys() -> pd.DataFrame:
    """Row keys of the test split, in the order the decoder scored them."""
    # 1) Best source: the project's own loader (needs data/download.py + build_dataset.py run).
    try:
        sys.path.insert(0, str(ROOT))
        from data.load import load_split
        _, _, test = load_split("standard")
        print("row keys: data.load.load_split('standard') test frame")
        return test[KEYS].astype(str).reset_index(drop=True)
    except Exception as e:  # dataset not built on this machine
        print(f"load_split unavailable ({type(e).__name__}); falling back to encoder parquets")
    # 2) Fallback: encoder predictions, which use the same test frame and order.
    files = sorted(set((RESULTS / "encoder").glob("preds_encoder_*.parquet"))
                   | set(RESULTS.glob("preds_encoder_*.parquet")))
    if not files:
        raise FileNotFoundError(
            "no row keys found: build the dataset (python data/download.py; "
            "python data/build_dataset.py) or add an encoder preds parquet to results/")
    ref = pd.read_parquet(files[0])[KEYS].astype(str).reset_index(drop=True)
    for f in files[1:]:
        if not pd.read_parquet(f)[KEYS].astype(str).reset_index(drop=True).equals(ref):
            raise ValueError(f"{f.name} has different row order/keys than {files[0].name}")
    print(f"row keys: {len(files)} encoder parquet(s), identical")
    return ref
 
 
def build(run_dir: Path, ref: pd.DataFrame) -> Path:
    probs = np.load(run_dir / "test_probs.npy")
    if probs.shape != (len(ref),):
        raise ValueError(f"{run_dir.name}: {probs.shape} probs vs {len(ref)} test rows")
    if not np.isfinite(probs).all() or probs.min() < 0 or probs.max() > 1:
        raise ValueError(f"{run_dir.name}: probs must be finite and in [0, 1]")
    df = ref.copy()
    df["p_met"] = probs.astype("float64")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"preds_{run_dir.name}.parquet"
    df.to_parquet(out, index=False)
    return out
 
 
def main(args: list[str]) -> None:
    ref = reference_keys()
    runs = [Path(a) for a in args] or sorted(RESULTS.glob("decoder_*/"))
    for run in runs:
        if (run / "test_probs.npy").exists():
            out = build(run, ref)
            d = pd.read_parquet(out)
            print(f"{out.relative_to(ROOT)}: {d.shape}, mean p_met {d.p_met.mean():.3f}")
 
 
if __name__ == "__main__":
    main(sys.argv[1:])
 