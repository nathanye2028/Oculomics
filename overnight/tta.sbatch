#!/bin/bash
# Test-time augmentation (average over the four training flips) for the 25 frozen cross-validation
# models: phone validation/test photos (cutoffs re-placed on augmented scores) and the atlas cameras,
# then the atlas and a paired comparison with the plain models. Development experiment.
#SBATCH -J oc_tta
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --mem=64g
#SBATCH -t 8:00:00
#SBATCH --no-requeue
#SBATCH -o slurm_logs/%x_%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
echo "=== job $SLURM_JOB_ID: TTA on $(hostname), $(date); code @ $(git rev-parse --short HEAD)"
PY="env PYTHONPATH=$PWD .venv/bin/python -u"
M=/data/users4/nshaik3/Datasets/mBRSET; D=/data/users4/nshaik3/Datasets
$PY camera_atlas.py score-phone --tta --mbrset-root $M --num-workers 10 --out exp_atlas_tta/phone/predictions.csv
for x in "brset_nikon $D/BRSET" "ddr $D/DDR" "aptos $D/Aptos"; do set -- $x
  $PY camera_atlas.py score --tta --dataset "$1" --root "$2" --mbrset-root $M --num-workers 10 --out "exp_atlas_tta/$1"
done
$PY camera_atlas.py analyze --skip-check --atlas exp_atlas_tta --cv-predictions exp_atlas_tta/phone/predictions.csv \
   --runs exp_cv_mixed --out exp_atlas_tta/atlas
$PY camera_atlas.py compare --base exp_atlas/atlas/atlas_runs.csv --new exp_atlas_tta/atlas/atlas_runs.csv \
   --folds 0 1 2 3 4 --out exp_atlas_tta/compare/compare.csv
echo "=== job $SLURM_JOB_ID ended $(date)"
