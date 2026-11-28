#!/bin/bash
# slurm/reach2.sh: submits the Reach 2 (across the body) runs as Slurm jobs.
# Run it on the login node (ssh arclogin), from ~/oculomics-systemic:
#
#   bash slurm/reach2.sh tests          unit tests of both checkouts on a CPU node (~30 min)
#   bash slurm/reach2.sh probe          RETFound embeddings + probes (1 GPU, about an hour)
#   bash slurm/reach2.sh cnn            the CNN arm on the same 5 folds: one GPU job per task x fold
#                                       (mBRSET 4 x 5, BRSET Canon 4 x 5; finished runs skip), then
#                                       the probe-vs-CNN comparison
#   bash slurm/reach2.sh age            cross-fitted age clock, 5 folds, then the pooled file  [prereg]
#   bash slurm/reach2.sh automorph      AutoMorph on BRSET Canon and on mBRSET              [prereg]
#   bash slurm/reach2.sh vessels        the pre-registered tests + forest plot              [prereg]
#   bash slurm/reach2.sh all            probe + cnn now; age, automorph and vessels too once the
#                                       pre-registration is final, all wired with dependencies
#   bash slurm/reach2.sh rec2           age + automorph + vessels alone (after 'all' held them)
#   bash slurm/reach2.sh aireadi-inspect / aireadi     AI-READI, once downloaded (AIREADI_RAW=<dir>)
#   bash slurm/reach2.sh gpu|cpu <command ...>         anything else, run in this checkout
#   bash slurm/reach2.sh status         your queue, and which results exist so far
#
# [prereg] = refused until vessel_prereg.json here is final, committed and unedited.
# Knobs (slurm/reach2_env.sh): PAR array tasks at a time (4), TASKS_M, TASKS_B, FOLDS, ...
# More sbatch options go in SB and win over the defaults, e.g. SB="-t 2-00:00:00" or
# SB="--gres=gpu:a100:1". FORCE=1 submits even when the same job is already queued.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f probe_systemic.py ] || { echo "[fatal] slurm/reach2.sh belongs to ~/oculomics-systemic"; exit 1; }
source slurm/reach2_env.sh
for v in ACCOUNT CPU_PARTITION GPU_PARTITION GPU_GRES; do
  case ${!v:-} in ""|"<"*) echo "[fatal] fill in $v in $SETTINGS first"; exit 1 ;; esac
done
DRY=${DRY:-0}                       # DRY=1 prints the sbatch lines instead of submitting
if [ "$DRY" != 1 ] && ! command -v sbatch >/dev/null; then
  echo "[fatal] no sbatch on $(hostname): run this on the login node (ssh arclogin)"; exit 1
fi
mkdir -p slurm_logs                 # Slurm does not create the log folder: a job without it dies silently
read -r -a X <<< "${SB:-}"
CPU=(-A "$ACCOUNT" -p "$CPU_PARTITION")
GPU=(-A "$ACCOUNT" -p "$GPU_PARTITION" --gres="$GPU_GRES")
AFTER=(--kill-on-invalid-dep=yes)   # a job waiting on a failed one is cancelled, not left pending
JOB=slurm/reach2_job.sbatch
ONE=(-o "slurm_logs/%x_%j.out")
ARR=(-o "slurm_logs/%x_%A_%a.out")
sub() {  # sub <sbatch args...>: the job id
  if [ "$DRY" = 1 ]; then         # a readable stand-in id: the job name plus its last argument
    local a name="" prev=""
    for a in "$@"; do [ "$prev" = -J ] && name=$a; prev=$a; done
    printf 'sbatch --parsable' >&2; printf ' %q' "$@" >&2; echo >&2
    echo "<${name}:${!#}>"; return
  fi
  local id; id=$(sbatch --parsable "$@") || exit 1; echo "${id%%;*}"
}
busy() {  # busy <job names>: refuse a second copy of jobs that write the same files
  [ "$DRY" = 1 ] && return 0
  local id
  id=$(squeue -h -u "$USER" -n "$1" -o %i 2>/dev/null | head -1 || true)
  if [ -n "$id" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "[fatal] a $1 job is already queued or running (job $id; squeue -u $USER): two copies would"
    echo "        write the same files. Wait for it or scancel it (FORCE=1 submits anyway)."; exit 1
  fi
}
words() { local a; read -r -a a <<< "$1"; echo "${#a[@]}"; }
held() { echo "[held] $1: vessel_prereg.json is not final, committed and unedited in $PWD."
         echo "       Fill it in, set status final + the date, commit and push, then on the box:"
         echo "       git fetch origin && git checkout --detach origin/disease/systemic-oculomics"; }
dep() {  # dep <kind> <ids...>: a --dependency option over the non-empty ids, or nothing
  local kind=$1 ids=() i; shift
  for i in "$@"; do [ -n "$i" ] && ids+=("$i"); done
  [ ${#ids[@]} -eq 0 ] || { local IFS=:; echo "--dependency=$kind:${ids[*]}"; }
}
X_=(${X[@]+"${X[@]}"})

P="" CM="" CB="" CMP="" A="" AP="" AMB="" AMM="" V=""

do_tests() {
  local id; id=$(sub "${CPU[@]}" -J r2_tests -c 8 --mem=32g -t 4:00:00 "${ONE[@]}" ${X_[@]+"${X_[@]}"} $JOB tests)
  echo "tests        job $id -> slurm_logs/r2_tests_$id.out"
}
do_probe() {
  busy r2_probe
  P=$(sub "${GPU[@]}" -J r2_probe -c 12 --mem=64g -t 8:00:00 "${ONE[@]}" ${X_[@]+"${X_[@]}"} $JOB probe)
  echo "probe        job $P -> slurm_logs/r2_probe_$P.out"
}
do_cnn() {
  busy r2_cnn_m,r2_cnn_b,r2_compare
  local nm nb frz
  nm=$(words "$TASKS_M"); nb=$(words "$TASKS_B")
  frz="ALL,TASKS_M=$TASKS_M,TASKS_B=$TASKS_B,FOLDS=$FOLDS"   # the index -> task, fold map is frozen here
  CM=$(sub "${GPU[@]}" -J r2_cnn_m -c 12 --mem=64g -t 12:00:00 --array="0-$((nm * FOLDS - 1))%$PAR" \
           --export="$frz" "${ARR[@]}" ${X_[@]+"${X_[@]}"} $JOB cnn_m)
  CB=$(sub "${GPU[@]}" -J r2_cnn_b -c 12 --mem=64g -t 1-12:00:00 --array="0-$((nb * FOLDS - 1))%$PAR" \
           --export="$frz" "${ARR[@]}" ${X_[@]+"${X_[@]}"} $JOB cnn_b)
  # afterany: the comparison judges only tasks whose folds all finished, so it runs even if one fails
  CMP=$(sub "${CPU[@]}" -J r2_compare -c 4 --mem=16g -t 2:00:00 $(dep afterany "$CM" "$CB" "$P") \
            "${AFTER[@]}" "${ONE[@]}" ${X_[@]+"${X_[@]}"} $JOB compare)
  echo "mBRSET CNN   job $CM ($nm tasks x $FOLDS folds, $PAR at a time) -> slurm_logs/r2_cnn_m_${CM}_<index>.out"
  echo "BRSET CNN    job $CB ($nb tasks x $FOLDS folds, $PAR at a time) -> slurm_logs/r2_cnn_b_${CB}_<index>.out"
  echo "             index = task number x $FOLDS + fold; mBRSET tasks: $TASKS_M; BRSET tasks: $TASKS_B"
  echo "compare      job $CMP, after both arrays${P:+ and the probe} -> slurm_logs/r2_compare_$CMP.out"
}
do_age() {
  prereg_final || { held age; exit 1; }
  [ -f "$AGE_DIR/pool_age_folds.py" ] || {
    echo "[fatal] $AGE_DIR is missing or not on the fold code. Push disease/retinal-age from the Mac, then:"
    echo "        cd $AGE_DIR && git fetch origin && git checkout --detach origin/disease/retinal-age"
    echo "        (no $AGE_DIR yet: cd ~/Oculomics && git worktree add --detach $AGE_DIR origin/disease/retinal-age)"
    exit 1; }
  busy r2_age,r2_age_pool
  A=$(sub "${GPU[@]}" -J r2_age -c 12 --mem=64g -t 2-00:00:00 --array="0-$((FOLDS - 1))%$PAR" \
          --export="ALL,FOLDS=$FOLDS" "${ARR[@]}" ${X_[@]+"${X_[@]}"} $JOB age)
  AP=$(sub "${CPU[@]}" -J r2_age_pool -c 2 --mem=8g -t 1:00:00 $(dep afterok "$A") "${AFTER[@]}" \
           "${ONE[@]}" ${X_[@]+"${X_[@]}"} $JOB age_pool)
  echo "age clock    job $A ($FOLDS folds) -> slurm_logs/r2_age_${A}_<fold>.out"
  echo "age pool     job $AP, after every fold succeeded -> slurm_logs/r2_age_pool_$AP.out"
}
automorph_ready() { [ -n "$AUTOMORPH_CMD" ] || [ -f "${AUTOMORPH_DIR:-/nonexistent}/run.sh" ]; }
automorph_help() {
  echo "[held] automorph: AutoMorph is not set up. Once, on the login node:"
  echo "         git clone https://github.com/rmaphoh/AutoMorph ~/AutoMorph"
  echo "         then build its conda env as its LOCAL.md says (name it automorph),"
  echo "       and submit with AUTOMORPH_DIR=~/AutoMorph (AUTOMORPH_ENV=<env> if named otherwise)."
}
do_automorph() {
  prereg_final || { held automorph; exit 1; }
  automorph_ready || { automorph_help; exit 1; }
  busy r2_automorph
  AMB=$(sub "${GPU[@]}" -J r2_automorph -c 12 --mem=64g -t 1-00:00:00 "${ONE[@]}" ${X_[@]+"${X_[@]}"} $JOB automorph brset_canon)
  AMM=$(sub "${GPU[@]}" -J r2_automorph -c 12 --mem=64g -t 1-00:00:00 "${ONE[@]}" ${X_[@]+"${X_[@]}"} $JOB automorph mbrset)
  echo "AutoMorph    jobs $AMB (BRSET Canon), $AMM (mBRSET) -> slurm_logs/r2_automorph_<job>.out"
}
do_vessels() {
  prereg_final || { held vessels; exit 1; }
  busy r2_vessels
  if [ -z "$AMB$AMM$AP" ] && [ "$DRY" != 1 ]; then   # submitted earlier: wait for whatever is still queued
    local q; q=$(squeue -h -u "$USER" -n r2_age,r2_age_pool,r2_automorph -o %A 2>/dev/null | sort -u | tr '\n' ' ' || true)
    # shellcheck disable=SC2086
    [ -z "${q// /}" ] || { AP=$(echo $q | tr ' ' ':'); echo "[info] vessel tests wait for queued jobs $q"; }
  fi
  local d; d=$(dep afterok "$AMB" "$AMM" "$AP")
  V=$(sub "${CPU[@]}" -J r2_vessels -c 4 --mem=16g -t 2:00:00 $d "${AFTER[@]}" \
          "${ONE[@]}" ${X_[@]+"${X_[@]}"} $JOB vessels)
  echo "vessel tests job $V${d:+ (${d#--dependency=})} -> slurm_logs/r2_vessels_$V.out"
  [ -n "$d" ] || echo "             no AutoMorph or age job queued: it runs now, on whatever outputs exist"
}

what=${1:-}; [ $# -gt 0 ] && shift
case $what in
  tests)      do_tests ;;
  probe)      do_probe ;;
  cnn)        do_cnn ;;
  age)        do_age ;;
  automorph)  do_automorph ;;
  vessels)    do_vessels ;;
  all)
    do_probe; do_cnn
    if prereg_final; then
      do_age
      if automorph_ready; then do_automorph; do_vessels
      else automorph_help; echo "[held] vessels: waits for AutoMorph"; fi
    else
      held "age clock, AutoMorph and the vessel tests"
      echo "       Then submit them with: bash slurm/reach2.sh rec2"
    fi ;;
  rec2)       # the steps 'all' held until the pre-registration was final
    prereg_final || { held rec2; exit 1; }
    do_age
    if automorph_ready; then do_automorph; do_vessels
    else automorph_help; echo "[held] vessels: waits for AutoMorph (then: bash slurm/reach2.sh vessels)"; fi ;;
  aireadi-inspect)
    [ -n "$AIREADI_RAW" ] || { echo "[fatal] AIREADI_RAW=<the FAIRhub download> bash slurm/reach2.sh aireadi-inspect"; exit 1; }
    id=$(sub "${CPU[@]}" -J r2_aireadi_inspect -c 2 --mem=8g -t 1:00:00 "${ONE[@]}" ${X_[@]+"${X_[@]}"} $JOB aireadi_inspect)
    echo "AI-READI inspect  job $id -> slurm_logs/r2_aireadi_inspect_$id.out (paste it before 'aireadi')" ;;
  aireadi)
    [ -n "$AIREADI_RAW" ] || { echo "[fatal] AIREADI_RAW=<the FAIRhub download> bash slurm/reach2.sh aireadi"; exit 1; }
    busy r2_aireadi
    id=$(sub "${GPU[@]}" -J r2_aireadi -c 12 --mem=64g -t 1-00:00:00 "${ONE[@]}" ${X_[@]+"${X_[@]}"} $JOB aireadi)
    echo "AI-READI     job $id -> slurm_logs/r2_aireadi_$id.out" ;;
  gpu|cpu)
    [ $# -gt 0 ] || { echo "usage: bash slurm/reach2.sh $what <command ...>"; exit 1; }
    if [ "$what" = gpu ]; then R=("${GPU[@]}" -c 12 --mem=64g); else R=("${CPU[@]}" -c 4 --mem=16g); fi
    id=$(sub "${R[@]}" -J "r2_$what" -t 1-00:00:00 "${ONE[@]}" ${X_[@]+"${X_[@]}"} $JOB run "$what" "$@")
    echo "$what job      $id -> slurm_logs/r2_${what}_$id.out (SB=\"-J <name>\" renames it)" ;;
  status)
    squeue -u "$USER" -o "%.12i %.18j %.9T %.11M %.11l %R" 2>/dev/null || echo "(squeue unavailable here)"
    count() { compgen -G "$1" | wc -l | tr -d ' '; }
    echo
    echo "finished fold runs (expected: tasks x $FOLDS)"
    echo "  mBRSET CNN   $(count "$CNN_M/*/ctrl_fold*_seed0.json") of $(( $(words "$TASKS_M") * FOLDS ))"
    echo "  BRSET CNN    $(count "$CNN_B/*/ctrl_fold*_seed0.json") of $(( $(words "$TASKS_B") * FOLDS ))"
    echo "  age clock    $(count "$AGE_DIR/$AGE_OUT/${AGE_COND}_fold*_seed0.json") of $FOLDS"
    echo "results to paste"
    for f in "$PROBE_OUT/mbrset/summary.md" "$PROBE_OUT/brset_canon/summary.md" "$CNN_M/summary.md" \
             "$CNN_B/summary.md" "$AGE_DIR/$AGE_OUT/predictions_oof_$AGE_COND.csv" \
             "$VESSEL_OUT/brset/summary.md" "$VESSEL_OUT/mbrset/summary.md"; do
      if [ -f "$f" ]; then echo "  [x] $f"; else echo "  [ ] $f"; fi
    done
    echo "pre-registration: $(prereg_final && echo 'final and committed' || echo 'NOT final (age, AutoMorph, vessels held)')"
    exit 0 ;;
  *)
    awk 'NR > 1 && /^set -euo/ {exit} NR > 1' "$0"; exit 1 ;;
esac
[ "$DRY" = 1 ] || echo "watch: bash slurm/reach2.sh status    logs: tail -f slurm_logs/<file>    cancel: scancel <job id>"
