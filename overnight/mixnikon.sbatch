#!/bin/bash
# Arm mixed+Nikon: the frozen recipe (REPORT 10.19's cv.sbatch, fold 0) with BRSET Nikon NF5050
# patients added to the tabletop training pool. Only --mix-camera (dropped) and --mix-split-file
# (Canon split + Nikon train rows) differ from the cross-validation runs. Development experiment.
# Usage (from ~/Oculomics): sbatch -A <acct> -p <gpu> --gres=<gpu> --array=0-4 overnight/mixnikon.sbatch
#SBATCH -J oc_mixnikon
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --mem=64g
#SBATCH -t 1-00:00:00
#SBATCH --no-requeue
#SBATCH -o slurm_logs/%x_%A_%a.out
source "${SLURM_SUBMIT_DIR:?submit with sbatch from ~/Oculomics}/slurm/job_env.sh" || exit 1
need_gpu
set -eo pipefail
S=${SLURM_ARRAY_TASK_ID:?}; K=0
OUT=exp_cv_mixnikon/fold$K/seed$S
[ ! -f "$OUT/referral.csv" ] || { echo "already done: $OUT"; exit 0; }
SPLIT=$HOME/oc_cutoff/cv/split_handheld_fold$K.csv
MIX=$HOME/oc_overnight/split_tabletop_canon_nikon_seed$S.csv
echo "=== job $SLURM_JOB_ID (${SLURM_ARRAY_JOB_ID}_$S): mixed+Nikon fold $K seed $S on $(hostname), $(date)"
nvidia-smi -L || true
echo "97a39c2c004fa055e340cb9513ce7b9052393059f911cb4c1ab088a8dd03a4ec  $SPLIT" | sha256sum -c - || exit 1
echo "2c76337bd110afc1463f6512f37275f8286e79f8261daf85017f2763846633e6  $HOME/oc_dev/train_phone_ceiling.py" | sha256sum -c - || exit 1
sha256sum "$MIX"
export HF_HUB_OFFLINE=1
mkdir -p "$OUT" ck_cv_mixnikon/fold$K
PYTHONPATH=$HOME/oc_dev:$PWD .venv/bin/python -u $HOME/oc_dev/train_phone_ceiling.py \
  --root /data/users4/nshaik3/Datasets/mBRSET --mix-root /data/users4/nshaik3/Datasets/BRSET \
  --phone-share 0.5 --split-file "$SPLIT" --mix-split-file "$MIX" \
  --backbone timm:mobilenetv4_conv_medium.e500_r256_in1k --image-size 512 \
  --select photo --seed "$S" --num-workers 10 --out "$OUT" --ckpt ck_cv_mixnikon/fold$K/seed$S.pt
echo "=== job ended $(date)"
