#!/bin/bash
#SBATCH --job-name=enc
#SBATCH --partition=courses-gpu    # gpu has A100s but was fully allocated on Nov 18
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#
# Submit with scripts/submit.sh, which creates logs/ and picks the GPU. Slurm cannot
# open the output file if logs/ is missing, and then the job dies with no log.
#
# Shortly before the time limit, training saves a resume checkpoint and stops. Submit
# the same command again to continue from it. Nothing is resubmitted automatically.

cd "$SLURM_SUBMIT_DIR"
# the venv's python links against this module's libpython, and batch jobs start without it
module load "${PY_MODULE:-python/3.13.5}"
source .venv/bin/activate
set -uo pipefail                   # after activate, which touches unset variables; no -e, we need the exit code

export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
export HF_HUB_OFFLINE=1            # compute nodes may have no internet; setup_cluster.sh cached the model
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

echo "job $SLURM_JOB_ID on $(hostname): python -m $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('torch', torch.__version__, 'sees', torch.cuda.get_device_name())" || exit 1

# Stop training STOP_MARGIN_MIN before the limit, leaving room for the checkpoint and a val pass
end=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
if end_s=$(date -d "$end" +%s 2>/dev/null); then
    export JOB_STOP_AT=$((end_s - ${STOP_MARGIN_MIN:-20} * 60))
    echo "time limit at $end; training stops by $(date -d @"$JOB_STOP_AT" +%T)"
fi

python -m "$@"
code=$?

if [ $code -eq 3 ]; then
    echo "Stopped before the time limit with a checkpoint saved. Submit the same command again to continue."
fi
exit $code
