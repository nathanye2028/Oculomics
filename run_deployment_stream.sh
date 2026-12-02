#!/usr/bin/env bash
# run_deployment_stream.sh — the simulated deployment (deployment_stream.py), one run per Canon
# sweep seed: that seed's checkpoint installed at a phone clinic, the handheld train split
# arriving in chunks, every arm scored on the held-out phone patients after each chunk.
#
#   cd ~/Oculomics && mkdir -p exp_stream
#   B=<BRSET root> M=<mBRSET root> PART=val bash run_deployment_stream.sh 0      # dress rehearsal on val
#   B=<BRSET root> M=<mBRSET root> bash run_deployment_stream.sh 0 1 2 3 4       # the result, on test
#
# Under Slurm, from ~/Oculomics on the login node (one GPU job; the seeds run in sequence):
#   SB="-J oc_stream -t 12:00:00" bash slurm/submit.sh gpu env B="$B" M="$M" bash run_deployment_stream.sh 0 1 2 3 4
#
# Knobs (environment): M (required), B (BRSET root: the tabletop replay of the retrained arms;
# without it only the label-free arms run), PART=test (held-out split; val while choosing
# settings, written to exp_stream_val), OUT=exp_stream, RR=exp_rr_canon and CKRR=ck_rr_canon (the
# sweep whose seed<s>.pt, split_handheld.csv and split_tabletop.csv are used), references
# ck_phone_mixed/seed<s>.pt and ck_phone_ceiling/seed<s>.pt when present (MIX_CK, PHONE_CK),
# ARMS, SCENARIOS, ORDERS=1, WORKERS=5, PY=.venv/bin/python, EXTRA (extra flags, e.g.
# EXTRA="--cutoff calibrated" to let the audit set a released model's cutoff; the default, rate, keeps
# the shipped device's referral share).
# LOCKBOX: the pre-registered lockbox split (REPORT 10.16), whose test patients this run never
# touches; default lockbox/split_handheld_lockbox.csv, else ~/oc_cutoff/lockbox/..., else the
# run refuses to start (LOCKBOX=none runs without it, for a split with no lockbox). Its SHA-256 must
# be the pre-registered one (LOCKBOX_SHA, default REPORT 10.16's CSV fingerprint; LOCKBOX_SHA=any skips).
# Idempotent: a seed whose stream_summary.txt exists is skipped.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
: "${M:?set M=<mBRSET root>}"
B=${B:-}
PART=${PART:-test}
if [ "$PART" = test ]; then OUT=${OUT:-exp_stream}; else OUT=${OUT:-exp_stream_$PART}; fi
RR=${RR:-exp_rr_canon}
CKRR=${CKRR:-ck_rr_canon}
MIX_CK=${MIX_CK:-ck_phone_mixed}
PHONE_CK=${PHONE_CK:-ck_phone_ceiling}
ORDERS=${ORDERS:-1}
WORKERS=${WORKERS:-5}
PY=${PY:-.venv/bin/python}
EXTRA=${EXTRA:-}
SCENARIOS=${SCENARIOS:-}
if [ -n "$B" ]; then
  ARMS=${ARMS:-}
else
  ARMS=${ARMS:-frozen adabn shallow_em2 shallow_em2_guard}
  echo "[note] no B (BRSET root): label-free arms only ($ARMS)"
fi
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(0 1 2 3 4)
[ -x "$PY" ] || { echo "[fatal] no python at $PY"; exit 1; }
[ -d "$M" ] || { echo "[fatal] mBRSET root not found: $M"; exit 1; }
if [ -n "$B" ] && [ ! -d "$B" ]; then echo "[fatal] BRSET root not found: $B"; exit 1; fi
if [ -z "${LOCKBOX:-}" ]; then
  for f in lockbox/split_handheld_lockbox.csv "$HOME/oc_cutoff/lockbox/split_handheld_lockbox.csv"; do
    if [ -f "$f" ]; then LOCKBOX=$f; break; fi
  done
fi
EXCL=()
if [ "${LOCKBOX:-}" = none ]; then
  echo "[note] LOCKBOX=none: no patients excluded"
elif [ -n "${LOCKBOX:-}" ] && [ -f "$LOCKBOX" ]; then
  LOCKBOX_SHA=${LOCKBOX_SHA:-207f753f7961fd1adfc3b009b0384ab2e1e357b33fe5552bd583c449249f8862}
  EXCL=(--exclude-split-file "$LOCKBOX")
  if [ "$LOCKBOX_SHA" != any ]; then EXCL+=(--exclude-sha256 "$LOCKBOX_SHA"); fi
else
  echo "[fatal] no lockbox split (lockbox/split_handheld_lockbox.csv or ~/oc_cutoff/lockbox/): the stream would"
  echo "        score and train on the pre-registered test patients (REPORT 10.16). Rebuild it with"
  echo "        make_lockbox_split.py, set LOCKBOX=<file>, or LOCKBOX=none for a split without one."
  exit 1
fi
mkdir -p "$OUT"

for s in "${SEEDS[@]}"; do
  ck="$CKRR/seed$s.pt"
  if [ ! -f "$ck" ]; then echo "[skip] seed$s: no $ck"; continue; fi
  if [ -f "$OUT/seed$s/stream_summary.txt" ]; then echo "[skip] seed$s ($OUT/seed$s/stream_summary.txt exists)"; continue; fi
  ARGS=(--ckpt "$ck" --target-root "$M" --eval-part "$PART" --orders "$ORDERS" --num-workers "$WORKERS"
        --out "$OUT/seed$s" ${EXCL[@]+"${EXCL[@]}"})
  if [ -n "$B" ]; then ARGS+=(--source-root "$B"); fi
  if [ -f "$RR/seed$s/split_handheld.csv" ]; then ARGS+=(--split-file "$RR/seed$s/split_handheld.csv"); fi
  if [ -f "$RR/seed$s/split_tabletop.csv" ]; then ARGS+=(--tabletop-split-file "$RR/seed$s/split_tabletop.csv"); fi
  if [ -f "$MIX_CK/seed$s.pt" ]; then ARGS+=(--reference "mixed=$MIX_CK/seed$s.pt"); fi
  if [ -f "$PHONE_CK/seed$s.pt" ]; then ARGS+=(--reference "phone=$PHONE_CK/seed$s.pt"); fi
  # shellcheck disable=SC2206
  if [ -n "$ARMS" ]; then ARGS+=(--arms $ARMS); fi
  # shellcheck disable=SC2206
  if [ -n "$SCENARIOS" ]; then ARGS+=(--scenarios $SCENARIOS); fi
  echo; echo "=== deployment stream seed$s (held-out: $PART)   $(date) ==="
  # shellcheck disable=SC2086
  "$PY" -u deployment_stream.py "${ARGS[@]}" $EXTRA
done

echo; echo "=== summary over seeds   $(date) ==="
"$PY" deployment_stream.py --summarize "$OUT"
