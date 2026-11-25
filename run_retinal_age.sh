#!/usr/bin/env bash
# run_retinal_age.sh — retinal age on the BRSET healthy cohort, scored on held-out
# BRSET patients and zero-shot on mBRSET (+ label-free AdaBN). Run on the GPU box:
#
#   tmux new -s ra
#   cd ~/Oculomics && mkdir -p exp_retinal_age && \
#     B=<BRSET root> M=<mBRSET root> bash run_retinal_age.sh 0 1 2 2>&1 | tee -a exp_retinal_age/sweep.log
#
# Per seed it trains the deployable student ($STUDENT) and, if TEACHER is set, a
# large timm backbone on the SAME patient split as a capacity reference:
#   student_seed<s>   $STUDENT (MobileNetV4-Small @384 by default)
#   teacher_seed<s>   $TEACHER (off by default; e.g. timm:convnext_small.fb_in22k_ft_in1k)
#   kd_seed<s>        with TEACHER (and KD=1, the default): $STUDENT distilled from teacher_seed<s>
#                     (regression KD: matches the teacher's predicted age; same split, same seed)
#   medium_seed<s>    MEDIUM=1: a MobileNetV4-Medium student (9 M params) on the same split — the
#                     capacity lever that still fits the phone budget (measure its Core ML latency)
#   ctrl_seed<s> /    GCG=<variant>: the paired Guided-Context-Gating ablation on the MobileNetV3-Small
#   gcg_seed<s>       trunk (GCG is V3-specific): same split, same recipe, gate on vs off; the summary
#                     pairs them. Variants: baseline | attention | cbam | se.
#   ceiling_seed<s>   CEILING=1: $STUDENT trained IN-DOMAIN on mBRSET's DR-grade-0 patients
#                     (--dataset mbrset --healthy dr0), scored on held-out mBRSET patients and
#                     on all of BRSET as the reverse transfer. This is the phone-domain ceiling:
#                     if it is far better than the transferred student, the phone images carry
#                     the age signal and the transfer is what fails.
# Every run also reports the external set DEVICE-CALIBRATED (2-fold linear fit on the
# external DR-0 patients, out-of-fold), next to zero-shot and AdaBN.
# Recipe knobs (each off by default): HEAD=ldl, TTA=1, PHONE_AUG=1, AGE_BALANCE=1, and
# MIX=1 for mixed-domain training (mBRSET DR-0 patients join training; the external numbers
# are then computed on mBRSET's held-out rows and conditions are named *_mix). AUX=1 adds
# ODIR-5K's "normal fundus" patients as an auxiliary training set (O=<root> or a kaggle: id;
# more labelled-age retinas, never external; conditions get _odir appended).
# Pre-flight: train_retinal_age.py --inspect prints the cohort (how many healthy
# images/patients survive the --healthy rule, age histogram per split) and fails
# loudly if the rule needs a column the CSV lacks (nodm needs BRSET's `diabetes`).
# Idempotent: a run whose JSON exists is skipped. Wall-clock: the healthy cohort is
# a fraction of BRSET (expect ~3-6k images), so a student run is well under an hour
# on an A100 @384 px.
set -euo pipefail

usage() {
  cat <<'USAGE'
usage: B=<BRSET root> M=<mBRSET root> [KNOB=value ...] bash run_retinal_age.sh [seed ...]

  required
    B              BRSET root      (dir holding fundus_photos/ + labels_brset.csv)
    M              mBRSET root     (dir holding images/ + labels_mbrset.csv)
  cohort
    HEALTHY        nodm | dr0 | gradable | all     (default nodm: no diabetes, DR 0, adequate quality)
    EXCLUDE_PATHOLOGY  1 = also drop patients with any BRSET ophthalmic flag (default 0)
    AGE_BALANCE    1 = sample train images by 1/sqrt(age-bin frequency)          (default 0)
    CEILING        1 = also train the in-domain mBRSET DR-0 ceiling per seed      (default 0)
    RECAL_GROUP    dr0 | all: external rows the device calibration is fit on    (default dr0)
    MIX            1 = mixed-domain training: mBRSET DR-0 train/val rows join training;
                   external = mBRSET held-out rows; run names get TAG=_mix          (default 0)
    EXTRA_WEIGHT   sampling weight multiplier for the mixed-in images              (default 1.0)
    O              ODIR-5K root, or kaggle:andrewmvd/ocular-disease-recognition-odir5k (fetched or
                   reused with kagglehub under $KAGGLEHUB_CACHE); required by AUX=1      (default "")
    AUX            1 = ODIR-5K "normal fundus" patients join training as an auxiliary set
                   (--aux-train-root; scored on its own test split, never external);
                   run names get TAG+=_odir                                            (default 0)
    AUX_WEIGHT     sampling multiplier for the auxiliary images                        (default 1.0)
    SKIP_STUDENT   1 = do not train student<TAG>_seed<s>: for a SECOND GPU running the teacher /
                   KD / medium / gcg arms into the same OUT and CK while the first GPU trains
                   the students (distinct run names, so the two never write the same file) (default 0)
  recipe
    HEAD           linear | ldl (label-distribution head)                          (default linear)
    TTA            1 = average four flip views at evaluation                       (default 0)
    PHONE_AUG      1 = smartphone-capture augmentation in training                 (default 0)
    KD             1 = with TEACHER, also distil it into the student (kd_seed<s>)  (default 1)
    KD_ALPHA       weight of the teacher-matching term                             (default 0.5)
    FEAT_W         cosine feature-matching weight                                  (default 0.0)
    TAG            suffix on condition names, e.g. _512 (MIX=1 defaults to _mix)   (default "")
  extra arms
    MEDIUM         1 = also train medium_seed<s> with MEDIUM_STUDENT                (default 0)
    MEDIUM_STUDENT backbone for that arm       (default timm:mobilenetv4_conv_medium.e500_r256_in1k)
    GCG            baseline | attention | cbam | se = also train ctrl/gcg pairs on GCG_STUDENT (default "")
    GCG_STUDENT    trunk for the GCG pair, must carry the gate (default mobilenetv3_small)
  cross-fitting
    FOLDS          e.g. 5: every arm runs as <cond>_fold<k>_seed<s> on a fixed patient-grouped
                   K-fold partition; pool_age_folds.py then pools each condition's TEST folds,
                   so every patient's age comes from a clock that never saw them  (default "")
    FOLD_LIST      the folds THIS invocation runs, to share them across GPUs (default: all)
    FOLD_SEED      seed of the fold partition (default 42)
    PY             python (default .venv/bin/python; in a worktree pass ~/Oculomics/.venv/bin/python)
    GPU            CUDA_VISIBLE_DEVICES for this invocation (default: unchanged)
  outputs
    OUT            results JSONs + summary + pooled predictions   (default exp_retinal_age)
    CK             checkpoints + per-run predictions CSVs         (default ck_retinal_age)
  models / training
    STUDENT        backbone (default timm:mobilenetv4_conv_small.e2400_r224_in1k)
    TEACHER        optional large backbone trained on the same split ("" = skip)
    TEACHER_LR     teacher learning rate                          (default 1e-4)
    TEACHER_EXTRA  extra flags for the teacher only, e.g. "--batch-size 8" at 512 px
                   (ConvNeXt-S at 512 px and batch 32 needs ~2x the 384 px DR runs; the
                   lab box's GPUs have 11.6 GiB)
    SIZE           image size                                     (default 384)
    EPOCHS         epochs per run                                 (default 30)
    LOSS           l1 | huber | mse                               (default l1)
    WORKERS        DataLoader workers                             (default 5)
    AMP            "" = trainer default, "--amp" / "--no-amp" to force
    EXTRA          extra flags for every run, e.g. "--ema-decay 0.999 --min-age 18"

example
    B=/data/BRSET/1.0.1 M=/data/mBRSET/1.0 TEACHER=timm:convnext_small.fb_in22k_ft_in1k bash run_retinal_age.sh 0 1 2
    # v4: mixed-domain + ODIR-5K auxiliary + the v3 levers + the Medium student, one job per 12 GB GPU
    B=... M=... O=kaggle:andrewmvd/ocular-disease-recognition-odir5k MIX=1 AUX=1 SIZE=512 HEAD=ldl TTA=1 \
      AGE_BALANCE=1 MEDIUM=1 EXTRA="--ema-decay 0.999" OUT=exp_retinal_age_v4 CK=ck_retinal_age_v4 bash run_retinal_age.sh 0 1 2
    # the clock of record (v5 medium_mix), cross-fitted over 5 folds, one seed, folds split across GPUs
    GPU=0 FOLDS=5 FOLD_LIST="0 1 2" B=... M=... MIX=1 MEDIUM=1 SKIP_STUDENT=1 SIZE=512 HEAD=ldl TTA=1 AGE_BALANCE=1 \
      EXTRA="--ema-decay 0.999" OUT=exp_retinal_age_cf CK=ck_retinal_age_cf bash run_retinal_age.sh 0
    GPU=1 FOLDS=5 FOLD_LIST="3 4" ...same...
USAGE
}
for a in "$@"; do case "$a" in -h|--help) usage; exit 0;; esac; done

cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
# The lab box's cards are ~12 GB: the trainer probes one training step at start-up and
# halves the batch (doubling gradient accumulation, same effective batch) until it fits,
# and skips a batch if a neighbour grabs memory mid-run (--auto-batch, on by default on
# CUDA). Still: one job per GPU. TEACHER_EXTRA="--batch-size 8" pre-empts the probe.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

: "${B:?set B=<BRSET root> (dir holding fundus_photos/ + labels_brset.csv); see --help}"
: "${M:?set M=<mBRSET root> (dir holding images/ + labels_mbrset.csv); see --help}"
HEALTHY=${HEALTHY:-nodm}
EXCLUDE_PATHOLOGY=${EXCLUDE_PATHOLOGY:-0}
AGE_BALANCE=${AGE_BALANCE:-0}
CEILING=${CEILING:-0}
RECAL_GROUP=${RECAL_GROUP:-dr0}
MIX=${MIX:-0}
EXTRA_WEIGHT=${EXTRA_WEIGHT:-1.0}
O=${O:-}
AUX=${AUX:-0}
AUX_WEIGHT=${AUX_WEIGHT:-1.0}
SKIP_STUDENT=${SKIP_STUDENT:-0}
export KAGGLEHUB_CACHE=${KAGGLEHUB_CACHE:-$HOME/.cache/kagglehub}
HEAD=${HEAD:-linear}
TTA=${TTA:-0}
PHONE_AUG=${PHONE_AUG:-0}
KD=${KD:-1}
KD_ALPHA=${KD_ALPHA:-0.5}
FEAT_W=${FEAT_W:-0.0}
TAG=${TAG:-}
[ "$MIX" = 1 ] && [ -z "$TAG" ] && TAG=_mix
[ "$AUX" = 1 ] && TAG="${TAG}_odir"
MEDIUM=${MEDIUM:-0}
MEDIUM_STUDENT=${MEDIUM_STUDENT:-timm:mobilenetv4_conv_medium.e500_r256_in1k}
GCG=${GCG:-}
GCG_STUDENT=${GCG_STUDENT:-mobilenetv3_small}
OUT=${OUT:-exp_retinal_age}
CK=${CK:-ck_retinal_age}
STUDENT=${STUDENT:-timm:mobilenetv4_conv_small.e2400_r224_in1k}
TEACHER=${TEACHER:-}
TEACHER_LR=${TEACHER_LR:-1e-4}
TEACHER_EXTRA=${TEACHER_EXTRA:-}
SIZE=${SIZE:-384}
EPOCHS=${EPOCHS:-30}
LOSS=${LOSS:-l1}
WORKERS=${WORKERS:-5}
AMP=${AMP:-}
EXTRA=${EXTRA:-}
PY=${PY:-.venv/bin/python}
FOLDS=${FOLDS:-}
FOLD_SEED=${FOLD_SEED:-42}
if [ -n "${GPU:-}" ]; then export CUDA_VISIBLE_DEVICES=$GPU; fi

SEEDS=("$@")
if [ ${#SEEDS[@]} -eq 0 ]; then
  if [ -n "$FOLDS" ]; then SEEDS=(0); else SEEDS=(0 1 2); fi
fi
if [ -n "$FOLDS" ]; then
  FOLD_LIST=${FOLD_LIST:-$(seq 0 $((FOLDS - 1)) | tr '\n' ' ')}
  for k in $FOLD_LIST; do
    [ "$k" -ge 0 ] && [ "$k" -lt "$FOLDS" ] || { echo "[fatal] fold $k is outside 0..$((FOLDS - 1))"; exit 1; }
  done
  # a teacher is per fold, and the KD arm looks for teacher<TAG>_seed<s>.pt: not wired for folds
  [ -z "$TEACHER" ] || { echo "[fatal] TEACHER/KD is not supported with FOLDS"; exit 1; }
  echo "[info] $FOLDS-fold cross-fitting (fold seed $FOLD_SEED): this invocation runs folds $FOLD_LIST"
fi
mkdir -p "$OUT" "$CK"
[ -d "$B" ] || { echo "[fatal] BRSET root not found: $B"; exit 1; }
[ -d "$M" ] || { echo "[fatal] mBRSET root not found: $M"; exit 1; }
# Auxiliary ODIR-5K set: flags kept apart from COMMON so the ceiling arm (in-domain mBRSET
# clock) never receives them.
AUXF=()
if [ "$AUX" = 1 ]; then
  [ -n "$O" ] || { echo "[fatal] AUX=1 needs O=<ODIR-5K root> or O=kaggle:andrewmvd/ocular-disease-recognition-odir5k"; exit 1; }
  case "$O" in
    # kagglehub prints its version warning and progress lines on stdout too: keep only the path (last line)
    kaggle:*) O=$($PY -c "import sys, kagglehub; print(kagglehub.dataset_download(sys.argv[1]))" "${O#kaggle:}" 2>/dev/null | tail -n 1) \
                || { echo "[fatal] kagglehub could not fetch $O"; exit 1; };;
  esac
  [ -d "$O" ] || { echo "[fatal] ODIR-5K root not found: $O"; exit 1; }
  AUXF=(--aux-train-root "$O" --aux-train-dataset odir --aux-healthy normal --aux-weight "$AUX_WEIGHT")
fi
$PY -c "import timm" 2>/dev/null || { echo "[fatal] timm missing: $PY -m pip install -r requirements.txt"; exit 1; }

COMMON=(--dataset brset --root "$B" --external-test-root "$M" --external-test-dataset mbrset
        --healthy "$HEALTHY" --image-size "$SIZE" --epochs "$EPOCHS" --loss "$LOSS"
        --num-workers "$WORKERS" --bn-adapt --recal-group "$RECAL_GROUP" --ckpt-dir "$CK" $AMP)
# The ceiling swaps the roles: train on mBRSET (DR-0 patients), external = BRSET. argparse keeps
# the LAST occurrence of a repeated flag, so these override the entries in COMMON.
CEIL=(--dataset mbrset --root "$M" --external-test-root "$B" --external-test-dataset brset --healthy dr0)
[ "$EXCLUDE_PATHOLOGY" = 1 ] && COMMON+=(--exclude-pathology)
[ "$AGE_BALANCE" = 1 ] && COMMON+=(--age-balance)
COMMON+=(--head "$HEAD")
[ "$TTA" = 1 ] && COMMON+=(--tta)
[ "$PHONE_AUG" = 1 ] && COMMON+=(--phone-aug)
[ "$MIX" = 1 ] && COMMON+=(--extra-train-root "$M" --extra-train-dataset mbrset --extra-healthy dr0 \
                           --extra-weight "$EXTRA_WEIGHT")
if [ "$MIX" = 1 ] && [ "$CEILING" = 1 ]; then
  echo "[warn] CEILING=1 ignored with MIX=1 (the ceiling trains on mBRSET, which MIX already mixes in)"; CEILING=0
fi

echo "=== pre-flight: cohort under --healthy $HEALTHY   $(date) ==="
# shellcheck disable=SC2086
$PY train_retinal_age.py "${COMMON[@]}" ${AUXF[@]+"${AUXF[@]}"} --inspect $EXTRA \
  || { echo "[fatal] cohort pre-flight failed (see above); nothing trained"; exit 1; }
if [ "$CEILING" = 1 ]; then
  echo "=== pre-flight: mBRSET DR-0 ceiling cohort   $(date) ==="
  # shellcheck disable=SC2086
  $PY train_retinal_age.py "${COMMON[@]}" "${CEIL[@]}" --inspect $EXTRA \
    || { echo "[fatal] ceiling cohort pre-flight failed (see above); nothing trained"; exit 1; }
fi

run() {  # run <name> <flags...>  (with FOLDS: one run per fold, <cond>_fold<k>_seed<s>)
  local name=$1; shift
  if [ -n "$FOLDS" ]; then
    local k
    for k in $FOLD_LIST; do
      run_one "${name%_seed*}_fold${k}_seed${name##*_seed}" "$@" --fold "$k" --n-folds "$FOLDS" --fold-seed "$FOLD_SEED"
    done
  else
    run_one "$name" "$@"
  fi
}

run_one() {  # run_one <name> <flags...>
  local name=$1; shift
  if [ -f "$OUT/$name.json" ]; then echo "[skip] $name (exists)"; return 0; fi
  echo; echo "=== $name   $(date) ==="
  local auxf=()
  case "$name" in ceiling*) ;; *) auxf=(${AUXF[@]+"${AUXF[@]}"});; esac   # the ceiling is in-domain only
  # shellcheck disable=SC2086
  $PY -u train_retinal_age.py "${COMMON[@]}" ${auxf[@]+"${auxf[@]}"} --run-name "$name" \
      --results-json "$OUT/$name.json" "$@" $EXTRA
}

for s in "${SEEDS[@]}"; do
  [ "$SKIP_STUDENT" = 1 ] || run "student${TAG}_seed$s" --seed "$s" --backbone "$STUDENT"
  if [ -n "$TEACHER" ]; then
    # shellcheck disable=SC2086
    run "teacher${TAG}_seed$s" --seed "$s" --backbone "$TEACHER" --lr "$TEACHER_LR" $TEACHER_EXTRA
    if [ "$KD" = 1 ]; then
      tpt="$CK/teacher${TAG}_seed$s.pt"
      if [ -f "$tpt" ] && [ -f "$CK/teacher${TAG}_seed$s.done" ]; then
        run "kd${TAG}_seed$s" --seed "$s" --backbone "$STUDENT" --teacher "$tpt" \
            --kd-alpha "$KD_ALPHA" --distill-feat-weight "$FEAT_W"
      else
        echo "[warn] teacher${TAG}_seed$s has no finished checkpoint ($tpt); kd${TAG}_seed$s skipped"
      fi
    fi
  fi
  if [ "$MEDIUM" = 1 ]; then
    run "medium${TAG}_seed$s" --seed "$s" --backbone "$MEDIUM_STUDENT"
  fi
  if [ -n "$GCG" ]; then
    run "ctrl${TAG}_seed$s" --seed "$s" --backbone "$GCG_STUDENT"
    run "gcg${TAG}_seed$s"  --seed "$s" --backbone "$GCG_STUDENT" --gcg "$GCG"
  fi
  if [ "$CEILING" = 1 ]; then
    run "ceiling${TAG}_seed$s" --seed "$s" --backbone "$STUDENT" "${CEIL[@]}"
  fi
done

if [ -n "$FOLDS" ]; then
  echo; echo "=== pooled out of fold   $(date) ==="
  for c in $(ls "$OUT" | sed -n 's/^\(.*\)_fold0_seed[0-9]*\.json$/\1/p' | sort -u); do
    rc=0; $PY pool_age_folds.py --dir "$OUT" --cond "$c" || rc=$?
    if [ "$rc" = 3 ]; then echo "[info] $c: not every fold is finished yet (the other GPU?); rerun when it is"
    elif [ "$rc" != 0 ]; then echo "[error] pool_age_folds.py failed for $c (exit $rc, see above)"; fi
  done
  echo "done=$(date)  ->  $OUT/predictions_oof_<cond>.csv (vessel_associations.py --age-gap on the systemic branch)"
  exit 0
fi

echo; echo "=== summary   $(date) ==="
$PY summarize_retinal_age.py --dir "$OUT"
echo; echo "=== age gap vs disease (patient-level, gradable images)   $(date) ==="
BCSV=$($PY -c "from brset_dataset import load_any; print(load_any('$B', 'brset')['csv'])" 2>/dev/null || true)
$PY analyze_age_gap.py --predictions "$OUT/predictions_pooled.csv" ${BCSV:+--brset-csv "$BCSV"} \
    --datasets brset mbrset --out "$OUT/associations" > /dev/null \
  && echo "-> $OUT/associations/age_gap_associations.md" \
  || echo "[warn] analyze_age_gap.py failed; run it by hand on $OUT/predictions_pooled.csv"
echo "done=$(date)  ->  $OUT/summary.md  +  $OUT/predictions_pooled.csv  +  $OUT/associations/"
