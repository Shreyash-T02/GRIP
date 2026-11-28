#!/bin/bash
# A3 external test (splits/protocol_v2_external.json): frozen v2 pipeline on untouched sets, isolated like reproduce.sh.
#   bash repro/external.sh [WORK=~/grip_ext_home]     (FROM=<step> to resume: segment|labels|features|predict|metrics)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; REAL_HOME="$HOME"; W="${1:-$HOME/grip_ext_home}"; PY="$REAL_HOME/lerobot-env/bin/python"
GPU="${GPU:-1}"; FROM="${FROM:-prepare}"; mkdir -p "$W"; LOG="$REPO/results/v2/external/logs"; mkdir -p "$LOG"
steps=(prepare segment labels features predict metrics); go=0
run() { echo "== $(date +%T) $1"; }
iso() { (export HOME="$W" HF_HOME="$REAL_HOME/.cache/huggingface" TORCH_HOME="$REAL_HOME/.cache/torch" CUDA_VISIBLE_DEVICES=$GPU; cd "$W/grip"; nice -n 10 "$PY" -I "$@"); }
for s in "${steps[@]}"; do
  [ "$s" = "$FROM" ] && go=1; [ $go = 1 ] || continue; run "$s"
  case $s in
    prepare)  "$PY" -I "$REPO/pipeline/external_v2.py" prepare "$W" 2>&1 | tee "$LOG/prepare.log" ;;
    segment)  iso pipeline/external_v2.py segment 2>&1 | tee "$LOG/segment.log" ;;
    labels)   for x in gripper_rule "vision_detect" "vision_detect --pre" vision_rule timing_rule label_model; do
                set -- $x; echo "-- $x" | tee -a "$LOG/labels.log"; iso "pipeline/$1.py" "${@:2}" 2>&1 | tail -20 | tee -a "$LOG/labels.log"; done ;;
    features) iso pipeline/features_v2.py 2>&1 | tail -5 | tee "$LOG/features.log" ;;
    predict)  (cd "$REPO"; CUDA_VISIBLE_DEVICES=$GPU nice -n 10 "$PY" -I pipeline/external_v2.py predict "$W") 2>&1 | tee "$LOG/predict.log" ;;
    metrics)  (cd "$REPO"; "$PY" -I pipeline/external_v2.py metrics "$W") 2>&1 | tee "$LOG/metrics.log" ;;
  esac
done
