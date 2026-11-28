# GRIP-Live: laptop + server workflow

Read this first on either machine, whether you are a person or an AI assistant.
- Everything about the robot itself (setup, run order, safety) is in `../HANDOFF.md` section 5.
- The ordered task list (what to do next, per machine) is `../ROADMAP.md`.
- This file says **which machine does what**, how data moves between them, and how to demo.

## The rule in one line

**The laptop runs the robot, records, and runs live inference. The lab server does everything else.**

| | Laptop (Windows, RTX 4060 8 GB) | Lab server (2× RTX 5080 16 GB, 48 cores, ~1.4 TB free) |
|---|---|---|
| Hardware | SO-101 (USB), D415 (+ D435 later) | none |
| Runs | `joint_check`, `calibrate`, `localize`, `grasp_executor`, `sync_runs`, later the live monitor | sim tests of every change, `watch_runs`, feature extraction, training, evaluation, the Visionary world model, report figures |
| Code | `git pull` only. Edits only to `config/cell.json` (port, serials, tuned thresholds) | all code is written, sim-tested and pushed here |
| Git | commits small outputs (`runs/cube_*`, `runs/calib_*`, `trials.jsonl`, `session.json`) and config | pulls and reviews them |
| Large data | recorded trials (`runs/grasp_*/trials/`, git-ignored), sent by `sync_runs.py` | receives them in `~/grip/hardware/runs/` |

## Why this split (and what was rejected)

The goal is fast trials on the robot and a demo that cannot fail because of the network.

1. **The robot loop never waits for the network or a GPU.**
   - The control loop, the safety checks and the cameras all run locally on the laptop at 30 Hz.
   - `sync_runs.py` copies finished trials in a separate process, so a slow or dropped connection only
     delays the copy and never slows the arm.
2. **Live inference stays on the laptop.**
   - *Rejected: streaming frames to the server GPU for live predictions.*
     - The abort decision has to land in a fixed window before the gripper closes, and campus
       Wi-Fi/VPN latency jitters.
     - A demo away from the lab may have no route to the server at all.
   - *Chosen: train on the server, copy the weights (`.pt`, ~100–400 MB) to the laptop, and run inference
     there.*
     - The 4060 is enough for one DINOv2-B frame per tick plus the small temporal head.
     - Latency is measured as part of HANDOFF 5.6 step 6.
3. **Everything that is not real-time uses the server.** The 5080s are about 2× a 4060 each, there are two of
   them, and they have twice the memory: training, feature extraction over thousands of videos, and the
   Visionary world model fit there and not on 8 GB.
4. **Problems are caught within minutes.** `watch_runs.py --follow` on the server checks every trial as it
   arrives, so a bad label threshold or a dropped camera shows up after a few trials, not after 200.

## How to make the hardware loop fast

Robot time per trial is ~15 s in sim at full speed. On hardware the time is set by joint speed and by
how often a human has to step in.

- **Ramp the speed only after it has proven safe:**
  1. `--speed 15` for the first 5–10 trials;
  2. then `--speed 30`;
  3. then the cell.json default.

  Never raise `cell.json` limits without re-running the sim tests.
- **Let the robot reset itself.** `grasp_executor` puts a held cube back at a random spot, so a human
  only steps in after a drop or an unreachable cube. These are counted as `human_resets` in
  `session.json`; aim for fewer than 1 in 10.
- **Sessions of 50 trials.** Change the lighting or the cube's start area between sessions. This variety
  is what the models need, and sessions are the unit of the bootstrap.
- **Keep the laptop lean during a session.** No training, no RealSense Viewer, no browser video. Leave
  `sync_runs.py` running; it only uses `scp`.
- **Tune the labels once, early.** In the first real session, compare `vision_held` and `stall_held` with
  what you saw. Then set `grasp.grip_empty_max` (and, if needed, `held_px_max` / `table_px_min`) in
  `cell.json` and commit.

## One-time setup (laptop)

1. **Repo and environment:** HANDOFF 5.3.
2. **Password-less SSH to the server** (PowerShell; `<user>@<server>` is the login you use for the lab
   server, plus `-J <jumphost>` if you normally go through one):
   ```powershell
   ssh-keygen -t ed25519                     # Enter for all defaults
   type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh <user>@<server> "cat >> ~/.ssh/authorized_keys"
   ssh <user>@<server> true                  # must return without asking for a password
   setx GRIP_SERVER "<user>@<server>"        # then open a NEW terminal
   ```
   - Off campus, connect the VPN first.
   - If the server is only reachable through a jump host, add a `Host` entry with `ProxyJump` to
     `%USERPROFILE%\.ssh\config` and use that alias as `GRIP_SERVER`.
3. **Check it:** `python hardware/sync_runs.py --once` should print `syncing ...` and exit.

## A data-collection session

**Laptop, terminal 1 (robot):**
```powershell
git pull
conda activate lerobot
python hardware/grasp_executor.py --n 50            # type 'go'; reset the cube when asked
```
**Laptop, terminal 2 (sync + live feed, leave running):**
```powershell
python hardware/sync_runs.py                         # copies each trial as soon as it is finished
                                                     # + streams the live status to the server (--no-live = off)
```
**Server (check as it arrives):**
```bash
cd ~/grip && git pull
python3 hardware/watch_runs.py --live                # what the robot is doing right now (every 2 s)
python3 hardware/watch_runs.py --follow              # each finished trial: OK or CHECK: <reason>
```

### Live feed: watching a running session from the server (and from Codex on the laptop)

```
LAPTOP                                                        SERVER
grasp_executor.py                                             ~/grip/hardware/runs/
  └ writes runs/grasp_<t>/live.json      (0.5 s)                LIVE.json                 newest status
           runs/grasp_<t>/live_d415.jpg  (1 s, 320x240)         grasp_<t>/live.json, live_d415.jpg
sync_runs.py ── one persistent SSH connection ──► live_recv.py  grasp_<t>/live_events.log  one line per change
             ── scp per finished trial ─────────►               grasp_<t>/trials/NNNN/    full recordings
```
- **No port is opened** on either machine. It is the same outgoing SSH login `sync_runs.py` already uses,
  so it works through the university network without a VPN tunnel or a public URL. The files on the server are
  readable only by your user.
- **Cost on the laptop:** one image copy per second inside the 30 Hz loop; JPEG + file writes run in a
  background thread. Sim: recorder p99 stays ≈ 7 ms (limit 15 ms). `grasp_executor.py --no-live` switches it off.
- **If the network drops,** the robot does not notice. The feed reconnects by itself, and finished trials are
  sent on the next round.
- **What `live.json` holds:** state (`trial` / `running` / `waiting` / `stopped` / `ended`), phase, trial
  number, done / n, held count, resets, the message shown to you (e.g. "put the cube back"), the last trial's
  result line, joint values and camera health.
- **Watching on the server:** the Claude session on the server reads `runs/LIVE.json`, `live_events.log`
  and the image, and runs `watch_runs.py --follow` for the per-trial checks.
- **Watching on the laptop (Codex or you):** the same files exist locally in `hardware/runs/grasp_<t>/`:
  `live.json` and `live_d415.jpg` are the current state; `trials.jsonl` has every finished trial. For the
  server's per-trial checks:
  `ssh %GRIP_SERVER% "cd grip && python3 hardware/watch_runs.py"`.
**After the session (laptop):**
```powershell
python hardware/sync_runs.py --once                  # make sure everything was sent
git add hardware/runs/grasp_*/trials.jsonl hardware/runs/grasp_*/session.json hardware/config/cell.json
git commit -m "hardware: session <date>, <n> trials" && git push
```
- Do not `git add` the `trials/` folders; they are ignored on purpose.
- Do not delete anything on the laptop until `watch_runs.py` on the server shows the session complete.

**Between sessions (server):** pull, extract features, (re)train and evaluate. Copy the newest model
weights to the laptop only for live runs and the demo:
```powershell
scp <user>@<server>:grip/hardware/models/<name>.pt hardware/models/
```

## The demo

**Main demo: live, laptop only, no network needed.**
1. The arm grasps the cube with a random logged offset.
2. The screen shows the scene (and wrist) view with GRIP's live p(held) bar.
3. On a predicted failure the arm stops *before* closing, re-localizes and retries.
4. Show 3–5 trials, mixing clean and perturbed grasps.

The live monitor is HANDOFF 5.6 step 6 and is not built yet. It is the next hardware piece after data
collection and the first model.

**Backup:** the same story as a video, cut from trials the recorder already saved (scene mp4 +
the p(held) curve computed offline on the server). Have it on the laptop in case the arm or a camera
misbehaves on the day.

**Results to show next to it (made on the server):**
- held / not-held rates per perturbation;
- predictor AUROC on held-out sessions;
- the closed-loop A/B/C/D success rates;
- the Visionary world-model comparison on the same trials.

## Rules for an AI assistant working on the laptop

- **Do not write or change code here.** Code changes are made and sim-tested on the server, then pulled.
  - Allowed edits: `hardware/config/cell.json` (port, camera serials, label thresholds measured on
    hardware).
  - If something in the code is broken, record the exact error and the command, commit nothing else,
    and leave the fix to the server.
- **Never raise speed, torque or workspace limits** in `cell.json`, and never skip `--sim` testing of a new
  motion. A human must be next to the arm, with a hand near the power switch, for every real run.
- **Never commit `runs/*/trials/`** (large) or anything secret.
- **Commit messages: no co-author or AI-attribution lines.** The repo owner's rule.
- **Do not train models on the laptop.** Training goes to the server.
- Before any real run, check that the laptop is up to date (`git pull`) and that the step before it in
  HANDOFF 5.5 has passed.
- **Watching a running session:** read `hardware/runs/grasp_<newest>/live.json` (current state; `t` is a
  Unix time, so a value more than ~5 s old means the executor is not running) and `trials.jsonl` (finished
  trials). Report problems to the person at the robot; never send commands to the robot yourself, and never
  start `grasp_executor.py` without the person saying so.
- **Never commit** `runs/*/live*` or `runs/LIVE.json` (ignored; transient).
