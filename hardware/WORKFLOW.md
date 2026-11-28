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

## How it works, end to end

The laptop and the server are joined by a link that streams everything from the laptop to the server as it
happens. You run two programs on the laptop. Everything else starts by itself.

```
                     LAPTOP                                              SERVER
 ┌───────────────────────────────────────────┐            ┌───────────────────────────────┐
 │ Terminal 1: grasp_executor.py             │            │                               │
 │   moves the arm at 30 Hz, records cameras │            │                               │
 │   on every event ──UDP (local only)──┐    │            │                               │
 │   also writes live.json / jpg locally│    │            │                               │
 │                                      ▼    │            │                               │
 │ Terminal 2: sync_runs.py                  │            │ live_recv.py (started by the  │
 │   ├─ LIVE connection (stays open) ────────┼── SSH ────►│  laptop over SSH) writes:     │
 │   │    status + 4 images/s                │            │   runs/LIVE.json              │
 │   │                                       │            │   runs/<session>/live_d415.jpg│
 │   │                                       │            │   runs/<session>/live_events.log
 │   └─ BULK connection (stays open) ────────┼── SSH ────►│   runs/<session>/trials/NNNN/ │
 │        each trial's videos, once finished │            │   (confirmed file by file)    │
 └───────────────────────────────────────────┘            └───────────────────────────────┘
        ▲                                                         │
   Claude (laptop) reads live.json                Claude watches: watch_runs.py --live / --follow
```

### One trial, step by step

1. **observe:** the executor gets the cube's position from the D415 depth image.
   - It sends "phase: observe".
   - Within milliseconds the server's `LIVE.json` says the same.
2. **hover → pregrasp → descend → close → lift → hold:** the arm moves.
   - The recorder saves the D415 video, depth, and joint positions and commands on every 30 Hz tick.
   - Each phase change goes out as soon as it happens.
   - A 320×240 snapshot goes out 4 times a second.
3. **label:** the trial is labelled automatically.
   - The vision label checks whether the cube is visibly still on the table.
   - The stall label checks whether the gripper stopped on an object.
   - Both go into the trial's record.
4. **place → end:** the cube is put down.
   - The trial's line is added to `trials.jsonl`.
   - The executor sends **`trial_done`**.
5. **Transfer:** `sync_runs` immediately sends that trial's folder (≈ 5 MB: mp4, depth, timing) over the bulk
   connection.
   - The server confirms every file.
   - Only then is the trial marked as sent (`runs/.synced.json`).
   - It usually arrives before the next trial has finished moving.
6. **Server check:** `watch_runs.py --follow` checks the trial and prints OK, or flags a problem:
   - dropped frames;
   - an undecided label;
   - the two labels disagreeing;
   - a recording that is too slow or too long.
7. **Waiting on you:** if the cube falls off or can't be found, the executor waits for the person at the robot.
   - The live status shows e.g. "waiting: put the cube back", so the server sees it too.

### Why it doesn't lag or break

- **Nothing checks on a timer.** Each event is pushed the moment it happens.
  - The pipeline adds ≈ 1 ms. The rest is the network: wired ≈ 1–5 ms, Wi-Fi ≈ 5–30 ms.
- **SSH logs in once per session.** Both connections stay open, so there's no handshake per file.
- **Two connections.** Big videos never delay a status message.
- **The robot never waits on the network.**
  - Sending over local UDP never blocks.
  - Images are encoded and sent from a background thread.
  - If the Wi-Fi drops, the arm doesn't notice. The link reopens and catches up.
- **No data is lost.**
  - A trial counts as sent only when the server confirms every file.
  - A scan every 10 s picks up anything that was missed.
- **Private.**
  - No port is opened on either machine.
  - Everything goes over the normal SSH login.
  - The files on the server are readable only by the owner.

### Who uses what

- **The person at the robot:**
  - starts the two terminals (see "A data-collection session" below);
  - types `go`;
  - handles the cube when asked.
- **Claude on the server:**
  - `watch_runs.py --live` shows what the robot is doing right now, with the measured lag.
  - `--follow` gives the quality check of each trial.
  - After a session it extracts DINOv2 features (`pipeline/features_live.py`) and evaluates the models.
- **Claude Code on the laptop:**
  - reads the local `hardware/runs/grasp_<newest>/live.json`, `live_d415.jpg` and `trials.jsonl`;
  - can ask the server for its checks with `ssh %GRIP_SERVER% "cd grip && python3 hardware/watch_runs.py"`;
  - watches and reports only, and never controls the robot (see the rules at the end).

**Later (Block 5):**
- The trained model runs **on the laptop** for the live grasp prediction.
- Its predictions go out over the same live connection, so the server records them too.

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

## Testing the link (once, before the first real session; no robot needed)

The arm and cameras stay unplugged. The laptop runs the sim twin through the real network and the real
SSH connection. Sim sessions go to `runs/sim/` on the laptop and to `runs/laptop_sim/` on the server, so they
never mix with real data.

| Step | Laptop (PowerShell / Anaconda Prompt, `conda activate lerobot`, in the repo folder) | Server (Claude does this) | Pass |
|---|---|---|---|
| L0 | `git pull` · `pip install -r hardware\requirements-laptop.txt` · `python hardware\setup_assets.py` · SSH key + `GRIP_SERVER` (One-time setup above) · `ssh %GRIP_SERVER% "echo ok"` | n/a | prints `ok`, **no password prompt** |
| L1 | `python hardware\sync_runs.py --selftest` | n/a | `PASS`; send the two numbers (round trip, MB/s) to Claude |
| L2 | terminal 2: `python hardware\sync_runs.py --sim` · terminal 1: `python hardware\grasp_executor.py --sim --n 10` | `python3 hardware/watch_runs.py --live` | every phase shows up on the server; `lag` < 100 ms |
| L3 | when it ends | `watch_runs.py --laptop-sim` · `features_live.py --sim --runs hardware/runs/laptop_sim` · `tests/test_features_live.py` on it | 10/10 trials arrived, vision = truth, tests pass |
| L4 | run `--n 20` again; in the middle **switch Wi-Fi off for ~20 s**, then on | watch `--live`: a "no update" warning, then it resumes | executor never stops; `sync_runs` prints "interrupted (reconnecting)" and then sends the missed trials; all 20 arrive |
| L5 | run `--n 10`; **Ctrl-C `sync_runs`** after trial 3, restart it after trial 6 | n/a | the trials sent while it was off arrive at restart (`runs\sim\.synced.json`) |
| L6 | ask Claude (laptop): "read `hardware/runs/sim/<newest grasp_*>/live.json` and `trials.jsonl` and tell me the state and the last trial" | n/a | it reports the same state the server shows |

When L1–L6 pass, the link is ready. A real session uses the same commands without `--sim`.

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

### Live feed: watching a running session from the server (and from Claude on the laptop)

```
LAPTOP                                                               SERVER  ~/grip/hardware/runs/
grasp_executor.py ─ UDP 127.0.0.1:47615, on every event ─┐
  (also writes runs/grasp_<t>/live.json + live_d415.jpg)  │
sync_runs.py ◄────────────────────────────────────────────┘
  ├─ "live" SSH connection, kept open ── status + images ──► live_recv.py ─► LIVE.json, <s>/live.json,
  │                                                                           <s>/live_d415.jpg, live_events.log
  └─ "bulk" SSH connection, kept open ── each trial, on 'trial_done' ─────► <s>/trials/NNNN/ (acknowledged)
```
**Nothing is polled; nothing logs in twice.**
- The executor pushes each change as it happens: phase, state, message, a joint update at ≤ 10 Hz,
  images at 4 Hz, and `trial_done`.
- `sync_runs` forwards it at once over an SSH connection that is already open.
- The finished trial goes over a second open connection, so 5 MB of video never delays a status message.

**Measured on the server, with a stand-in for the network:**

| | Lag |
|---|---|
| Pipeline overhead (event → file on the server) | **≈ 1 ms** |
| Real lag | that + the network's one-way time: wired campus ≈ 1–5 ms, Wi-Fi ≈ 5–30 ms, off-campus VPN ≈ 20–80 ms |
| A trial lands on the server | as soon as it is sent after it ends: ≈ 5 MB at Wi-Fi speed ≈ 1–2 s. The next trial takes ≈ 12 s, so it never backs up |

`watch_runs.py --live` prints the measured lag and round trip on every line. `sync_runs` prints the round trip
once a minute.
- **For the lowest lag:** plug the laptop into the lab's wired network, and leave `sync_runs` running for the
  whole session. It logs in once.
- **No port is opened** on either machine. UDP stays on the laptop's own 127.0.0.1, and both connections are
  ordinary outgoing SSH, so the university firewall needs no change. The files on the server are readable
  only by your user.
- **Cost on the laptop:** inside the 30 Hz loop, at most 4 image copies a second. JPEG encoding and sending
  run in a background thread. The UDP send never blocks, even if `sync_runs` is not running. Sim:
  recorder p99 6–8 ms (limit 15 ms). `grasp_executor.py --no-live` switches it off.
- **If the network drops,** the robot does not notice. Both connections reopen by themselves. A trial only
  counts as sent once the server acknowledges every file (`runs/.synced.json`), and anything missed is sent
  by the 10 s fallback scan.
- **What `live.json` holds:** state (`trial` / `running` / `waiting` / `stopped` / `ended`), phase, trial
  number, done / n, held count, resets, the message shown to you (e.g. "put the cube back"), the last trial's
  result line, joint values and camera health. On the server it also has `lag_ms` and `link_rtt_ms`.
- **Watching on the server:** the Claude session follows `live_events.log` (one line per change) and runs
  `watch_runs.py --follow` for the per-trial checks.
- **Watching on the laptop (Claude or you):** the same `live.json` / `live_d415.jpg` are written locally in
  `hardware/runs/grasp_<t>/` at the moment of each event, and `trials.jsonl` has every finished trial.
  For the server's per-trial checks:
  `ssh %GRIP_SERVER% "cd grip && python3 hardware/watch_runs.py"`.

**Options considered and not used:**

| Option | Why not |
|---|---|
| Public tunnel (Cloudflare / ngrok) | the lab network resets these connections, and it would put lab images on a public URL |
| Reverse SSH port (`ssh -R`) + web page | any user on the shared server could open that port; a web page polls, which adds lag |
| Tailscale / ZeroTier / MQTT / ZeroMQ | need installs or an open port on a shared server with no sudo; no faster than SSH that is already open |
| WebRTC video | only buys smoother video; status and trials are the point, and 4 Hz images are enough to watch |
| Running inference on the server | ruled out earlier: the control loop must not depend on the network |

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

- See also `CLAUDE.md` at the repo root (loaded automatically by Claude Code on both machines).
- **Code is written and sim-tested on the server.** On the laptop:
  - Allowed edits: `hardware/config/cell.json` (port, camera serials, label thresholds measured on
    hardware).
  - Small fixes needed to unblock a hardware step only, on a `laptop/<topic>` branch (never `main`), with the
    exact error and command in the commit message; the server reviews and merges.
  - `laptop_workspace/` is an archive of Codex's earlier laptop scripts and evidence: read it, don't build on it.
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
