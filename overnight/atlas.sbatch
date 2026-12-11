#!/bin/bash
# Camera atlas: the 25 frozen cross-validation checkpoints on one unseen-camera dataset.
# Usage (from ~/Oculomics): sbatch -A <acct> -p <gpu partition> --gres=<gpu> overnight/atlas.sbatch <dataset> <root>
#SBATCH -J atlas
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --mem=64g
#SBATCH -t 8:00:00
#SBATCH --no-requeue
#SBATCH -o slurm_logs/%x_%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?run with sbatch from ~/Oculomics}"
echo "=== job $SLURM_JOB_ID: atlas $1 on $(hostname), $(date)"; nvidia-smi -L || true
echo "code @ $(git rev-parse --short HEAD)"
PYTHONPATH=$PWD .venv/bin/python -u camera_atlas.py score --dataset "$1" --root "$2" \
  --checkpoints 'ck_cv_mixed/fold*/seed*.pt' --runs exp_cv_mixed \
  --mbrset-root /data/users4/nshaik3/Datasets/mBRSET --num-workers 10 --out "exp_atlas/$1"
echo "=== job $SLURM_JOB_ID ended $(date)"
