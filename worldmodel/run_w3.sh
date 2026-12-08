#!/bin/bash
# Part B W3 driver (splits/protocol_wm.json + amendments). Runs on GPU0+GPU1 of the server.
#   bash worldmodel/run_w3.sh WMS            WMS = "zs" or "zs ft" (ft only if the W5 act19 gate passed)
# Steps (each resumable: imagine skips finished closes):
#   1 real features (DINOv2 at t_p, state, proposed actions; real future for C1 / video metrics only)
#   2 imagination per world model x condition (real, zero, shuffle), K = 4, sharded over the two GPUs
#   3 DINOv2 of the imagined frames + DINOv2-cosine/PSNR; LPIPS
#   4 evaluators (M0 M1 M4 C1 once; M2 M3 per world model and condition; shuffled-label M3), metrics
set -euo pipefail
cd "$(dirname "$0")/.."
WMS="${1:?usage: run_w3.sh \"zs\" | \"zs ft\"}"; FT_CKPT="${FT_CKPT:-$HOME/ext/ckpt/w5/run1/best/dynamics}"
JPY=$HOME/ext/visionary/.venv/bin/python; TPY=hardware/.venv-lr/bin/python; LOG=logs/wm/w3; mkdir -p $LOG
export XLA_PYTHON_CLIENT_PREALLOCATE=false
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "== $(date +%T) real features"
CUDA_VISIBLE_DEVICES=0 nice $TPY -I worldmodel/wm_features.py real 2>&1 | tee $LOG/real.log | tail -1
for wm in $WMS; do
  ck=""; [ "$wm" = ft ] && ck="--ckpt $FT_CKPT"
  for cond in real zero shuffle; do
    echo "== $(date +%T) imagine $wm $cond"
    for g in 0 1; do
      CUDA_VISIBLE_DEVICES=$g nice $JPY -I worldmodel/imagine.py --wm $wm $ck --cond $cond --shard $g/2 > $LOG/imag_${wm}_${cond}_$g.log 2>&1 &
    done; wait
    grep -h IMAGINE_DONE $LOG/imag_${wm}_${cond}_*.log
    CUDA_VISIBLE_DEVICES=0 nice $TPY -I worldmodel/wm_features.py imag --run ${wm}_$cond 2>&1 | tee $LOG/feat_${wm}_$cond.log | tail -1 &
    CUDA_VISIBLE_DEVICES=1 nice $JPY -I worldmodel/video_metrics.py --run ${wm}_$cond 2>&1 | tee $LOG/lpips_${wm}_$cond.log | tail -1 &
    wait
  done
done
echo "== $(date +%T) evaluators"
E="nice $TPY -I worldmodel/evaluate.py run"
CUDA_VISIBLE_DEVICES=0 $E --model M0; CUDA_VISIBLE_DEVICES=0 $E --model M1; CUDA_VISIBLE_DEVICES=0 $E --model M4; CUDA_VISIBLE_DEVICES=0 $E --model C1
for wm in $WMS; do for cond in real zero shuffle; do
  CUDA_VISIBLE_DEVICES=0 $E --model M3 --imag ${wm}_$cond
  if [ $cond = real ]; then CUDA_VISIBLE_DEVICES=0 $E --model M2 --imag ${wm}_$cond; fi
done; done
last=$(echo $WMS | awk '{print $NF}')
CUDA_VISIBLE_DEVICES=0 $E --model M3 --imag ${last}_real --shuffle_labels
$TPY -I worldmodel/evaluate.py metrics 2>&1 | tee $LOG/metrics.log
echo "== $(date +%T) W3 done"
