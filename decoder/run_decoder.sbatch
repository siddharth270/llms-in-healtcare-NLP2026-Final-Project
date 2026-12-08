#!/bin/bash
# GPT-2 + LoRA judge training on the cluster. Submit from the repo root:
#   mkdir -p logs            # Slurm needs this folder BEFORE the job starts
#   sbatch run_decoder.sbatch
#
# decoder/train.py has no resume support: if the time limit hits, nothing is saved.
# So start with --epochs 3, check how long it took in the log, then plan more epochs.

#SBATCH --job-name=decoder-judge
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1     # the GPU the team's scripts and encoder runs use
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"

module load anaconda3/2024.06
source activate judge_env

export USE_HUB_KERNELS=0           # avoids the Hub-kernels crash on older GPUs
export HF_HUB_OFFLINE=1            # GPT-2 was cached during setup
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

echo "job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('torch', torch.__version__, 'sees', torch.cuda.get_device_name())" || exit 1

python -m decoder.train \
    --init pretrained --variant full --label hard \
    --batch_size 4 --grad_accum 8 --epochs 3 \
    --out_dir results/decoder_gpt2_pretrained_full_hard_run2
