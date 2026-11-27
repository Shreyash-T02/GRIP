#!/usr/bin/env bash
# Reproduce the v2 offline study from a CLEAN CLONE of the GitHub repo, from raw video to every number.
#
#   bash repro/reproduce.sh [WORKDIR]        # default WORKDIR=~/grip_repro_home ; ~1.5 h on one GPU
#   python repro/compare.py WORKDIR/grip     # then: regenerated outputs vs the committed ones
#   FROM=grid bash repro/reproduce.sh WORKDIR   # resume an existing clone at a step (after `git pull` in the clone)
#
# How it stays isolated: the pipeline scripts use ~/grip as their root (and the frozen label rules are hashed, so
# they are not edited). The run therefore sets HOME=WORKDIR, so ~/grip == WORKDIR/grip (the clone) and the real
# repo is never read or written. Raw datasets (6.5 GB, pinned revisions, read-only) are symlinked, model weights
# come from the normal HF / torch caches. Committed outputs are moved aside first (annotations_ref/, results_ref/,
# splits/folds_v2.ref.csv) so every result is recomputed, not skipped.
#
# Not re-run: the dataset download (pinned by revision; audit_sources checks it) and the midterm human labeling
# (its output, annotations/gold_v2.csv, is an input here).
set -euo pipefail
REAL_HOME="$HOME"
W="${1:-$REAL_HOME/grip_repro_home}"
SRC="$REAL_HOME/grip"
PY="$REAL_HOME/lerobot-env/bin/python"
GPU="${GPU:-0}"
FROM="${FROM:-}"
if [ -n "$FROM" ]; then
  [ -d "$W/grip" ] || { echo "FROM=$FROM needs an existing clone in $W/grip"; exit 1; }
  C="$W/grip"; cd "$C"; echo "== resume at '$FROM' in $C ($(git rev-parse --short HEAD))"
else
[ -e "$W/grip" ] && { echo "$W/grip exists; remove it or pick another WORKDIR"; exit 1; }
mkdir -p "$W"

URL="$(git -C "$SRC" remote get-url origin)"
echo "== clone $URL ($(git -C "$SRC" rev-parse --short HEAD) locally)"
git clone --quiet "$URL" "$W/grip"
C="$W/grip"; cd "$C"
echo "clone at $(git rev-parse --short HEAD)"
ln -s "$SRC/datasets" "$C/datasets"

# committed outputs -> reference copies, so nothing is skipped as "already exists"
mkdir -p annotations_ref
for f in alkatt_attempts.csv alkatt_positions.csv alkatt_triage.csv gripper_rule.csv vision_boxes.parquet \
         vision_boxes_pre.parquet vision_rule.csv timing_rule.csv labels_v2_auto.csv label_model_params.json \
         attempt_detector.csv; do
  [ -f "annotations/$f" ] && git mv -k "annotations/$f" "annotations_ref/$f"
done
git mv results results_ref && mkdir results
git mv splits/folds_v2.csv splits/folds_v2.ref.csv
fi

export HOME="$W" HF_HOME="$REAL_HOME/.cache/huggingface" TORCH_HOME="$REAL_HOME/.cache/torch" \
       MPLCONFIGDIR="$W/.mpl" CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
LOG="$C/repro_logs"; mkdir -p "$LOG"
step() { local name="$1"; shift; local t0=$SECONDS
         if [ -n "$FROM" ]; then [ "$name" = "$FROM" ] && FROM="" || { echo "   skip $name"; return 0; }; fi
         echo "== $name  $(date +%H:%M:%S)"
         nice -n 10 "$@" > "$LOG/$name.log" 2>&1 || { echo "FAILED: $name (see $LOG/$name.log)"; tail -20 "$LOG/$name.log"; exit 1; }
         echo "   ok $((SECONDS - t0)) s"; }

step audit        "$PY" -I pipeline/audit_sources.py
[ -z "$FROM" ] && mv splits/protocol.json splits/protocol.frozen.json         # segment refuses to overwrite a frozen protocol (by design):
step segment      "$PY" -I pipeline/segment_alkatt.py        # regenerate it aside, keep it for compare.py, restore the frozen one
[ -f splits/protocol.frozen.json ] && { mv splits/protocol.json splits/protocol.regen.json; mv splits/protocol.frozen.json splits/protocol.json; }
step gripper_rule "$PY" -I pipeline/gripper_rule.py
step vision_det   "$PY" -I pipeline/vision_detect.py
step vision_pre   "$PY" -I pipeline/vision_detect.py --pre
step vision_rule  "$PY" -I pipeline/vision_rule.py
step timing_rule  "$PY" -I pipeline/timing_rule.py
step label_model  "$PY" -I pipeline/label_model.py
step audit_dev    "$PY" -I pipeline/label_audit.py --split dev
step audit_hold   "$PY" -I pipeline/label_audit.py --split holdout
step features     "$PY" -I pipeline/features_v2.py --procs 6
step folds        "$PY" -I pipeline/train_v2.py folds
step check        "$PY" -I pipeline/train_v2.py check
step grid         "$PY" -I pipeline/train_v2.py grid
step metrics      "$PY" -I pipeline/train_v2.py metrics
step attempt_det  "$PY" -I pipeline/attempt_detector.py
step addendum     "$PY" -I pipeline/extras_v2.py all
step errors       "$PY" -I pipeline/error_analysis_v2.py
step figures      "$PY" -I pipeline/figures_v2.py
echo "== all steps done $(date +%H:%M:%S). Now: $PY $SRC/repro/compare.py $C"
