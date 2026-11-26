# GRIP — resume Tue 2026-11-03 (saved Mon 23:59)
State: pilot done, protocol FROZEN (splits/protocol.sha256 = 357c5225…), features done (features/, 1830 attempts).
Backup of all small state: ~/grip/backups/grip_state_*.tar.gz (clips/features are regenerable).

## Morning steps
1. Laptop PowerShell: `ssh -L 8765:localhost:8765 -L 5903:localhost:5903 thorats@10.136.244.48`
2. Check: `tmux attach -t grip_midterm` (windows: label, prerender). Prerender should say 1396/1396.
   If the label server is gone: `source ~/lerobot-env/bin/activate; cd ~/grip; nice -n 10 python -I pipeline/label_tool.py serve --mode label`
3. Owner: OK `features/crop_check.png` (cube + gripper visible in crops).
4. Owner: label 90 min at http://127.0.0.1:8765 (tool stops at budget, finishes current episode).
5. Then `serve --mode recheck` (10%), `--mode adjudicate` if disagreements, then `label_tool.py export`.
6. Claude: class_by_group.csv -> choose k -> freeze folds -> core runs 1-4 -> error analysis prep. Report starts 19:30, submit 23:30.

## PAUSED Tue 2026-11-03 (label mode, 141 labeled: fail 118 / success 22 / exclude 1, 44.5 of 90 active min used)
- Crop check: OK'd by owner. Label server still running (tmux grip_midterm:label, 127.0.0.1:8765) -> just reopen the page; resumes at clip 142.
- Pause cost <= 3 min of budget (gaps capped at 180 s).
- Firefox in VNC: icon launcher flaky; launch from a VNC terminal:
  env XAUTHORITY=~/.Xauthority DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1012/bus /snap/bin/firefox http://127.0.0.1:8765 &
  (or use the laptop browser via the SSH tunnel)
- After budget: serve --mode recheck -> adjudicate -> export -> `nice -n 10 python -I pipeline/train_core.py all` (dry-run OK).
- Owner still to confirm 4 modelling choices: PCA comps standardized; MLP weight decay = sklearn alpha; no MLP class weight; inner selection = mean inner-fold bacc, ties -> first in grid.
- Note: failures are the majority so far (opposite of the agreement's assumption); constant baseline will predict fail.
