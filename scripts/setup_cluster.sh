#!/bin/bash
# One-time setup. Research Computing asks that this NOT run on the login node, so
# open a CPU session on a compute node first (no GPU needed):
#
#   srun --pty /bin/bash
#   cd /scratch/$USER/llms-in-healtcare-NLP2026-Final-Project
#   module load python/3.13.5      # the only Python module on Explorer
#   bash scripts/setup_cluster.sh
#   exit                           # give the node back
#
# Safe to rerun: every step skips work that is already done.

set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "This looks like the login node. Run 'srun --pty /bin/bash' first, then rerun this script."
    exit 1
fi

PY=${PYTHON:-python3}
MODEL=${MODEL:-answerdotai/ModernBERT-base}
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}

"$PY" -c 'import sys; assert sys.version_info >= (3, 10), f"need Python >= 3.10, got {sys.version.split()[0]}; try module load python"'

if [ ! -d .venv ]; then
    "$PY" -m venv .venv
fi
source .venv/bin/activate
pip install --quiet --upgrade pip

# The cu126 wheels still carry P100 (sm_60) and V100 (sm_70) kernels; the default
# PyPI wheel (CUDA 12.8+/13) has dropped one or both.
if ! python -c "import torch, sys; a = torch.cuda.get_arch_list(); sys.exit(not ('sm_60' in a and 'sm_70' in a))" 2>/dev/null; then
    pip install --upgrade --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126
fi
# Only what the encoder needs. The full requirements.txt pins numpy<2, which has no
# wheels for the cluster's Python 3.13 and would try to compile from source.
# transformers pinned to the version the encoder was developed on.
pip install --quiet "transformers==5.23.0" numpy pandas pyarrow requests tqdm

mkdir -p logs "$HF_HOME"

if [ ! -f data/processed/meta_eval.parquet ]; then
    python data/download.py --only meta_eval.jsonl eval.jsonl
    python data/build_dataset.py
fi

# Downloads the model into $HF_HOME so jobs can load it with HF_HUB_OFFLINE=1
python - "$MODEL" <<'EOF'
import sys, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from data.load import load_split

train, val, test = load_split("standard")
print(f"data ok: {len(train):,} / {len(val):,} / {len(test):,} rows")
AutoTokenizer.from_pretrained(sys.argv[1])
AutoModelForSequenceClassification.from_pretrained(sys.argv[1], num_labels=1)
print(f"model cached: {sys.argv[1]}")
print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, kernels for {torch.cuda.get_arch_list()}")
EOF

echo
echo "Setup done. Type 'exit' to leave this compute node, then from the login node:"
echo "    bash scripts/submit.sh smoke"
