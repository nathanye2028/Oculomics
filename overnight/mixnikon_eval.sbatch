#!/bin/bash
# Evaluate arm mixed+Nikon (overnight/mixnikon.sbatch, fold 0, seeds 0-4) on the unseen cameras and
# compare it, paired by seed, with the fold-0 cross-validation runs. Development experiment.
# Usage (from ~/Oculomics): sbatch -A <acct> -p <gpu> --gres=<gpu> --dependency=afterok:<array> overnight/mixnikon_eval.sbatch
#SBATCH -J oc_mixnikon_eval
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --mem=64g
#SBATCH -t 6:00:00
#SBATCH --no-requeue
#SBATCH -o slurm_logs/%x_%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
echo "=== job $SLURM_JOB_ID: mixed+Nikon evaluation on $(hostname), $(date); code @ $(git rev-parse --short HEAD)"
PY="env PYTHONPATH=$PWD .venv/bin/python -u"
M=/data/users4/nshaik3/Datasets/mBRSET; D=/data/users4/nshaik3/Datasets
n=$(ls exp_cv_mixnikon/fold0/seed*/referral.csv 2>/dev/null | wc -l)
[ "$n" -eq 5 ] || { echo "[fatal] $n of 5 mixed+Nikon runs finished"; exit 1; }
$PY camera_atlas.py collect --runs exp_cv_mixnikon --mbrset-root $M --out exp_cv_mixnikon/collect/predictions.csv
for x in "ddr $D/DDR" "aptos $D/Aptos"; do set -- $x
  $PY camera_atlas.py score --dataset "$1" --root "$2" --checkpoints 'ck_cv_mixnikon/fold0/seed*.pt' \
     --runs exp_cv_mixnikon --mbrset-root $M --num-workers 10 --out "exp_atlas_mixnikon/$1"
done
$PY camera_atlas.py analyze --skip-check --atlas exp_atlas_mixnikon --cv-predictions exp_cv_mixnikon/collect/predictions.csv \
   --runs exp_cv_mixnikon --brset-root $D/BRSET --out exp_atlas_mixnikon/atlas
$PY camera_atlas.py compare --base exp_atlas/atlas/atlas_runs.csv --new exp_atlas_mixnikon/atlas/atlas_runs.csv \
   --folds 0 --out exp_atlas_mixnikon/compare/compare.csv
echo "=== job $SLURM_JOB_ID ended $(date)"
