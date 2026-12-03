#!/bin/bash
cd ~/grip
for c in 5000 10000 20000 30000; do
  until [ -f datasets/sim_policy/policies/act100/ckpt_$c.pt ]; do sleep 20; done; sleep 10
  CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl nice -n 10 hardware/.venv-lr/bin/python -I hardware/sim/policy_sim.py rollout --tag act100 --ckpt $c 2>&1 | grep --line-buffered -v Warning >> logs/sim_policy/rollouts.txt
done
echo ALL_ROLLOUTS_DONE >> logs/sim_policy/rollouts.txt
