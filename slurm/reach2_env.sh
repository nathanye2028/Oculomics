# slurm/reach2_env.sh: settings shared by slurm/reach2.sh and every Reach 2 job.
#
# The cluster settings (ACCOUNT, CPU_PARTITION, GPU_PARTITION, GPU_GRES, B, M) come
# from the RetinaReach kit's untracked settings file, so the account code is kept in
# one place and never in git. Every value below can be overridden on the command
# line, e.g.  TASKS_M="hypertension" PAR=2 bash slurm/reach2.sh cnn
SETTINGS=${SETTINGS:-$HOME/Oculomics/slurm/settings.sh}
[ -f "$SETTINGS" ] || { echo "[fatal] no $SETTINGS (ACCOUNT, partitions, B, M); set SETTINGS=<file>"; exit 1; }
# shellcheck disable=SC1090
source "$SETTINGS"
: "${B:?$SETTINGS sets no B (BRSET root)}"
: "${M:?$SETTINGS sets no M (mBRSET root)}"

PY=${PY:-$HOME/Oculomics/.venv/bin/python}       # this worktree's own .venv is a broken symlink
AGE_DIR=${AGE_DIR:-$HOME/oculomics-age}          # disease/retinal-age checkout (the age clock)
FOLDS=${FOLDS:-5}
FOLD_SEED=${FOLD_SEED:-42}                       # the CNN, probe and age folds all use it
PAR=${PAR:-4}                                    # array tasks of one kind running at a time

# Recommendation 1: the CNNs and the probes on the same folds and covariates
TASKS_M=${TASKS_M:-hypertension nephropathy myocardial_infarction neuropathy}
COVARIATES_M=${COVARIATES_M:-age sex}
TASKS_B=${TASKS_B:-cm_hypertension cm_heart_disease cm_cardiovascular_event cm_dyslipidemia}
COVARIATES_B=${COVARIATES_B:-age sex diabetes}
CAMERA=${CAMERA:-Canon CR}
CNN_M=${CNN_M:-exp_systemic_folds};  CK_M=${CK_M:-ck_systemic_folds}
CNN_B=${CNN_B:-exp_cm_folds};        CK_B=${CK_B:-ck_cm_folds}
PROBE_OUT=${PROBE_OUT:-exp_probe}

# Recommendation 2: the cross-fitted age clock (the v5 medium_mix recipe), AutoMorph, the tests
AGE_OUT=${AGE_OUT:-exp_retinal_age_cf}
AGE_CK=${AGE_CK:-ck_retinal_age_cf}
AGE_COND=medium_mix
AM_ROOT=${AM_ROOT:-$HOME/automorph}
VESSEL_OUT=${VESSEL_OUT:-exp_vessels}
AUTOMORPH_DIR=${AUTOMORPH_DIR:-}                 # a clone of github.com/rmaphoh/AutoMorph ...
AUTOMORPH_ENV=${AUTOMORPH_ENV:-automorph}        # ... and the conda env its LOCAL.md builds
AUTOMORPH_CMD=${AUTOMORPH_CMD:-}                 # or any command that runs it on $AUTOMORPH_DATA

# Recommendation 3: AI-READI, once downloaded
AIREADI_RAW=${AIREADI_RAW:-}                     # the FAIRhub download
AIREADI_DIR=${AIREADI_DIR:-$HOME/aireadi}        # converted images + labels_aireadi.csv
AIREADI_TARGET_ARGS=${AIREADI_TARGET_ARGS:-}     # e.g. --albumin-source "<name>" if targets asks

prereg_final() {  # vessel_prereg.json in this checkout: status final, tracked, and unedited
  local f=${1:-vessel_prereg.json}
  grep -Eq '"status"[[:space:]]*:[[:space:]]*"final"' "$f" 2>/dev/null \
    && git ls-files --error-unmatch "$f" >/dev/null 2>&1 \
    && git diff --quiet HEAD -- "$f"
}
