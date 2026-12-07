set -e
cd ~/grip
hardware/.venv-lr/bin/python -I worldmodel/clips.py --n 4 --ctx 16 --out worldmodel/cache/w0_clips16.npz
PY="nice ~/ext/visionary/.venv/bin/python -I worldmodel/w0_spike.py worldmodel/cache/w0_clips16.npz"
export JAX_PLATFORMS=cpu
for sh in -1 0 1; do eval $PY --ctx 4 --shift $sh --variants convert --out worldmodel/cache/w0s/c4_s${sh}_k4; done
eval $PY --ctx 8  --variants convert,zero --out worldmodel/cache/w0s/c8_s0_k4
eval $PY --ctx 16 --variants convert,zero --out worldmodel/cache/w0s/c16_s0_k4
eval $PY --ctx 8  --sample_steps 16 --variants convert --out worldmodel/cache/w0s/c8_s0_k16
echo SWEEP_DONE
