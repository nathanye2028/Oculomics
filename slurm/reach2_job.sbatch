#!/bin/bash
# slurm/reach2_job.sbatch: one Reach 2 step as a Slurm job. Submit it through
# slurm/reach2.sh, which adds the account, partition, GPU, resources and log name;
# the lines below are only fallbacks.
#SBATCH -J r2_job
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --mem=64g
#SBATCH -t 1-00:00:00
#SBATCH -o slurm_logs/%x_%j.out
set -euo pipefail
SYS=${SLURM_SUBMIT_DIR:?submit this with: bash slurm/reach2.sh <step>}
cd "$SYS"
[ -f probe_systemic.py ] || { echo "[fatal] submit from ~/oculomics-systemic (disease/systemic-oculomics), not $SYS"; exit 1; }
source slurm/reach2_env.sh

# torch and numpy start one thread per core of the whole node unless told otherwise
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS PYTHONUNBUFFERED=1
CPUS=${SLURM_CPUS_PER_TASK:-4}
WORKERS=$(( CPUS > 3 ? CPUS - 2 : 1 ))           # DataLoader workers inside the allocation

step=${1:?which step}; shift
echo "=== job ${SLURM_JOB_ID:-?}${SLURM_ARRAY_TASK_ID:+, array task $SLURM_ARRAY_TASK_ID}: $step on $(hostname), $(date)"
echo "    partition ${SLURM_JOB_PARTITION:-?}, $CPUS CPUs ($WORKERS loader workers), ${SLURM_MEM_PER_NODE:-?} MB, GPU ${CUDA_VISIBLE_DEVICES:-none}"
echo "    systemic code @ $(git rev-parse --short HEAD 2>/dev/null || echo '?'), age clock @ $(git -C "$AGE_DIR" rev-parse --short HEAD 2>/dev/null || echo 'none')"
# keep the step's own exit status: the afterok dependencies read it
trap 'rc=$?; echo "=== job ${SLURM_JOB_ID:-?} ($step) ended with exit status $rc, $(date)"; exit $rc' EXIT

fatal() { echo "[fatal] $*"; exit 1; }
need_gpu() {  # stop at once rather than train for a day on the CPU
  [ -x "$PY" ] || fatal "no python at $PY"
  "$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' \
    || fatal "torch sees no GPU in this job (submit it with bash slurm/reach2.sh, which asks for one)"
}
need_prereg() {
  prereg_final || fatal "vessel_prereg.json in $SYS is not final, committed and unedited: finish it,
        commit and push it, refresh this checkout, then resubmit (results must not exist before it)"
}
task_fold() {  # task_fold "<task list>": T and K from the array index (index = task * FOLDS + fold)
  local i=${SLURM_ARRAY_TASK_ID:?this step runs as an array job}
  local ts; read -r -a ts <<< "$1"
  [ "$i" -lt $(( ${#ts[@]} * FOLDS )) ] || fatal "array index $i is outside ${#ts[@]} tasks x $FOLDS folds"
  T=${ts[$(( i / FOLDS ))]}; K=$(( i % FOLDS ))
}
probe_env=(PY="$PY" B="$B" M="$M" OUT="$PROBE_OUT" TASKS_M="$TASKS_M" COVARIATES_M="$COVARIATES_M"
           TASKS_B="$TASKS_B" COVARIATES_B="$COVARIATES_B" CAMERA="$CAMERA" FOLDS="$FOLDS"
           FOLD_SEED="$FOLD_SEED" CNN_M="$CNN_M" CNN_B="$CNN_B")

case $step in
  tests)    # both checkouts' unit tests on the cluster's own Python
    rc=0
    "$PY" -m pytest -q -ra --durations=10 tests/ || rc=$?
    if [ -f "$AGE_DIR/pool_age_folds.py" ]; then
      (cd "$AGE_DIR" && "$PY" -m pytest -q -ra tests/) || rc=$?
    else
      echo "[warn] $AGE_DIR has no pool_age_folds.py (not updated to the fold code): its tests skipped"
    fi
    exit $rc ;;

  probe)    # Recommendation 1: embeddings (GPU, minutes), probes, pooled summaries, comparison
    need_gpu
    env "${probe_env[@]}" bash run_probe_systemic.sh ;;

  cnn_m)    # one mBRSET task x fold of the CNN arm
    need_gpu; task_fold "$TASKS_M"
    echo "[info] mBRSET CNN: $T, fold $K of $FOLDS"
    env PY="$PY" M="$M" TASKS="$T" FOLDS="$FOLDS" FOLD_LIST="$K" FOLD_SEED="$FOLD_SEED" \
        COVARIATES="$COVARIATES_M" OUT="$CNN_M" CK="$CK_M" WORKERS="$WORKERS" bash run_systemic.sh 0 ;;

  cnn_b)    # one BRSET (Canon) task x fold of the CNN arm
    need_gpu; task_fold "$TASKS_B"
    echo "[info] BRSET CNN ($CAMERA): $T, fold $K of $FOLDS"
    env PY="$PY" B="$B" M="$M" TASKS="$T" CAMERA="$CAMERA" FOLDS="$FOLDS" FOLD_LIST="$K" \
        FOLD_SEED="$FOLD_SEED" COVARIATES="$COVARIATES_B" OUT="$CNN_B" CK="$CK_B" WORKERS="$WORKERS" \
        bash run_brset_cm.sh 0 ;;

  compare)  # after the CNN arrays: clean CNN summaries, then the probe script again (skips what
            # exists; its last step judges probe vs CNN wherever both arms finished every fold)
    for f in features/mbrset_retfound.npz features/brset_retfound.npz; do
      [ -f "$f" ] || fatal "no $f: the probe job has not finished (bash slurm/reach2.sh probe)"
    done
    # shellcheck disable=SC2086
    "$PY" summarize_systemic.py --dir "$CNN_M" --tasks $TASKS_M --control ctrl || echo "[warn] no mBRSET CNN summary"
    # shellcheck disable=SC2086
    "$PY" summarize_systemic.py --dir "$CNN_B" --tasks $TASKS_B --control ctrl || echo "[warn] no BRSET CNN summary"
    env "${probe_env[@]}" bash run_probe_systemic.sh ;;

  age)      # one fold of the cross-fitted, bias-corrected age clock
    need_gpu; need_prereg
    [ -f "$AGE_DIR/pool_age_folds.py" ] || fatal "$AGE_DIR is not on the fold code (push disease/retinal-age, then refresh it)"
    K=${SLURM_ARRAY_TASK_ID:?this step runs as an array job}
    cd "$AGE_DIR"
    env PY="$PY" B="$B" M="$M" FOLDS="$FOLDS" FOLD_LIST="$K" FOLD_SEED="$FOLD_SEED" MIX=1 MEDIUM=1 \
        SKIP_STUDENT=1 SIZE=512 HEAD=ldl TTA=1 AGE_BALANCE=1 EXTRA="--ema-decay 0.999" \
        WORKERS="$WORKERS" OUT="$AGE_OUT" CK="$AGE_CK" bash run_retinal_age.sh 0 ;;

  age_pool) # every fold's test partition, once: the bias check and predictions_oof_<cond>.csv
    cd "$AGE_DIR"
    "$PY" pool_age_folds.py --dir "$AGE_OUT" --cond "$AGE_COND" --seeds 0 ;;

  automorph)  # stage one dataset (symlinks) and run AutoMorph on it
    need_gpu; need_prereg
    name=${1:?automorph brset_canon|mbrset}
    case $name in
      brset_canon) args=(--dataset brset --root "$B" --camera "$CAMERA") ;;
      mbrset)      args=(--dataset mbrset --root "$M") ;;
      *) fatal "automorph knows brset_canon and mbrset (AI-READI: one device at a time, see RUNBOOK 7.3)" ;;
    esac
    if [ -z "$AUTOMORPH_CMD" ]; then
      [ -f "$AUTOMORPH_DIR/run.sh" ] || fatal "set AUTOMORPH_DIR to an AutoMorph clone (or AUTOMORPH_CMD)"
      command -v conda >/dev/null || fatal "no conda in this job: submit from a shell where conda works"
    fi
    stage="$AM_ROOT/$name"
    "$PY" automorph_stage.py "${args[@]}" --out "$stage"
    export AUTOMORPH_DATA="$stage"
    if [ -n "$AUTOMORPH_CMD" ]; then
      echo "+ $AUTOMORPH_CMD"; bash -c "$AUTOMORPH_CMD"
    else
      set +u                                          # conda's activate scripts read unset variables
      # shellcheck disable=SC1091
      source "$(conda info --base)/etc/profile.d/conda.sh"
      conda activate "$AUTOMORPH_ENV"
      set -u
      (cd "$AUTOMORPH_DIR" && sh run.sh)
    fi
    [ -f "$stage/Results/M3/Disc_Features.csv" ] || fatal "AutoMorph ended without $stage/Results/M3/Disc_Features.csv" ;;

  vessels)  # the pre-registered tests, the negative control, the age gap and the forest plot
    need_prereg
    gap=()
    oof="$AGE_DIR/$AGE_OUT/predictions_oof_$AGE_COND.csv"
    if [ -f "$oof" ]; then gap=(--age-gap "$oof")
    else echo "[warn] no $oof: the BRSET forest gets no age-gap rows (bash slurm/reach2.sh age)"; fi
    rc=0
    "$PY" vessel_associations.py --automorph "$AM_ROOT/brset_canon" --dataset brset --root "$B" \
        --prereg vessel_prereg.json ${gap[@]+"${gap[@]}"} --out "$VESSEL_OUT/brset" || rc=$?
    "$PY" vessel_associations.py --automorph "$AM_ROOT/mbrset" --dataset mbrset --root "$M" \
        --prereg vessel_prereg.json --out "$VESSEL_OUT/mbrset" || rc=$?
    exit $rc ;;

  aireadi_inspect)  # read the names before trusting any of them
    [ -n "$AIREADI_RAW" ] || fatal "set AIREADI_RAW=<the FAIRhub download>"
    "$PY" aireadi_dataset.py inspect --root "$AIREADI_RAW" ;;

  aireadi)  # Recommendation 3: convert, measured targets, embeddings, probes, the outside check
    need_gpu
    [ -n "$AIREADI_RAW" ] || fatal "set AIREADI_RAW=<the FAIRhub download>"
    "$PY" aireadi_dataset.py convert --root "$AIREADI_RAW" --out "$AIREADI_DIR" --workers "$WORKERS"
    # shellcheck disable=SC2086
    "$PY" aireadi_dataset.py targets --root "$AIREADI_RAW" --out "$AIREADI_DIR" $AIREADI_TARGET_ARGS
    "$PY" extract_retfound.py --dataset aireadi --root "$AIREADI_DIR" --out features/aireadi_retfound.npz
    for t in sbp log_uacr moca htn_measured albuminuria moca_impaired; do
      "$PY" probe_systemic.py --dataset aireadi --root "$AIREADI_DIR" --task "$t" \
          --features features/aireadi_retfound.npz --covariate-features age dm_pre dm_oral dm_insulin \
          --n-folds "$FOLDS" --fold-seed "$FOLD_SEED" --out "$PROBE_OUT/aireadi"
    done
    "$PY" summarize_systemic.py --dir "$PROBE_OUT/aireadi" --tasks htn_measured albuminuria moca_impaired --control probe
    if compgen -G "$PROBE_OUT/brset_canon/cm_hypertension/probe_fold*_seed0_probe.npz" >/dev/null \
       && compgen -G "$CK_B/cm_hypertension/ctrl_fold*_seed0.pt" >/dev/null; then
      "$PY" score_external.py --task cm_hypertension --dataset aireadi --root "$AIREADI_DIR" \
          --probes "$PROBE_OUT/brset_canon/cm_hypertension/probe_fold*_seed0_probe.npz" \
          --features features/aireadi_retfound.npz \
          --checkpoints "$CK_B/cm_hypertension/ctrl_fold*_seed0.pt" --out exp_external/aireadi_htn
    else
      echo "[warn] no BRSET hypertension probes or CNN fold checkpoints yet: the outside check skipped"
    fi ;;

  run)      # anything else, in this checkout: run gpu|cpu <command ...>
    mode=${1:-}; shift || true
    case $mode in gpu) need_gpu ;; cpu) ;; *) fatal "run takes gpu or cpu first, not '$mode'" ;; esac
    [ $# -gt 0 ] || fatal "no command given"
    echo "+ $*"
    "$@" ;;

  *) fatal "unknown step '$step'" ;;
esac
