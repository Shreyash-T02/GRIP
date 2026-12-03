#!/bin/bash
cd ~/grip; export MUJOCO_GL=egl; PY=hardware/.venv-lr/bin/python; L=logs/sim_policy/rerun.txt
nice -n 10 $PY -I hardware/sim/policy_sim.py demos 2>&1 | grep -v Warning >> $L || { echo FAILED_demos >> $L; exit 1; }
CUDA_VISIBLE_DEVICES=1 nice -n 10 $PY -I hardware/sim/policy_sim.py train --tag act100 2>&1 | grep --line-buffered -v Warning > logs/sim_policy/train_act100_rerun.txt &
for c in 5000 10000 20000 30000; do
  until [ -f datasets/sim_policy/policies/act100/ckpt_$c.pt ]; do sleep 20; done; sleep 10
  CUDA_VISIBLE_DEVICES=0 nice -n 10 $PY -I hardware/sim/policy_sim.py rollout --tag act100 --ckpt $c 2>&1 | grep --line-buffered -v Warning >> $L
done
wait
$PY -I hardware/sim/policy_sim.py summary 2>&1 | grep -v Warning >> $L
echo ROLLOUTS_DONE >> $L
