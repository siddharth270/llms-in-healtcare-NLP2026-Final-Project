#!/bin/bash
# Submit an encoder job (1 GPU) from the login node. This only queues a job; the work
# runs on a GPU node. Run scripts/setup_cluster.sh once first.
#
#   bash scripts/submit.sh smoke                                   # small end-to-end check, run this first
#   bash scripts/submit.sh train --target hard --seed 1            # trains, then scores test
#   GPU=p100 TIME=04:00:00 bash scripts/submit.sh train --target soft --seed 1
#   bash scripts/submit.sh predict checkpoints/encoder/full_hard_s1
#
# GPU: v100 (default), p100, any, or a raw gres string such as gpu:v100-sxm2:1.
# TIME: Slurm time limit. If training hits it, it saves a checkpoint and stops;
# submit the same command again to continue.

set -euo pipefail
cd "$(dirname "$0")/.."

[ -d .venv ] || { echo "no .venv: run bash scripts/setup_cluster.sh first"; exit 1; }
[ -f data/processed/meta_eval.parquet ] || { echo "no data: run bash scripts/setup_cluster.sh first"; exit 1; }
mkdir -p logs

case "${GPU:-v100}" in
    v100) export SBATCH_GRES=gpu:v100-sxm2:1 ;;
    p100) export SBATCH_GRES=gpu:p100:1 ;;
    any)  export SBATCH_GRES=gpu:1 ;;
    *)    export SBATCH_GRES=$GPU ;;
esac
[ -n "${TIME:-}" ] && export SBATCH_TIMELIMIT=$TIME

kind=${1:?usage: submit.sh smoke|train|predict [args...]}
shift
case $kind in
    smoke)   args=(encoder.train --limit 200 --epochs 2 --fresh --predict
                   --out checkpoints/encoder/smoke "$@") ;;
    train)   args=(encoder.train --predict "$@") ;;
    predict) args=(encoder.predict "$@") ;;
    *)       echo "unknown job kind: $kind"; exit 1 ;;
esac
export SBATCH_JOB_NAME=enc-$kind

id=$(sbatch --parsable scripts/run_gpu.sh "${args[@]}")
echo "submitted job $id ($SBATCH_GRES): python -m ${args[*]}"
echo "    squeue -u \$USER              # queue state"
echo "    tail -f logs/enc-${kind}_${id}.out"
