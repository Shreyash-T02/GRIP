# Windows laptop handoff — 2026-12-06

Written on the server on 2026-12-06, the day before the report deadline (**Mon 2026-12-07, 11:59 pm, no late
days**). This file supersedes Codex's laptop handoff of 2026-11-27, which is archived in
`hardware/HANDOFF_WINDOWS_codex_20261127.md` (history only, for the voltage investigation and the old arm).

Read with: `CLAUDE.md` (rules), `HANDOFF.md` (what exists and why), `ROADMAP.md` ("Laptop status" has the
full H2/H3 log, written by the laptop), `hardware/WORKFLOW.md` (server ↔ laptop split).

---

## 0. Where things stand

| Part | State |
|---|---|
| Offline study (v2, Alkatt CubeToBowl) | **Done and frozen.** All numbers in the report reproduce bit-exactly from a clean clone. |
| Simulation studies (MuJoCo twin) | **Done.** GRIP-Live pipeline tested in sim; GRIP on ACT-policy closes in sim (Addendum 3 + amendment). |
| Final report | **Done on the server**, apart from the owner's checklist in section 2. Snapshot branch `report/final`. |
| Hardware (GRIP-Live) | **In progress on the laptop.** New arm built and calibrated, H2 passed, H3 (camera calibration) next. |

Nothing on the hardware side blocks the report. The report describes the real robot only as "bring-up in
progress" (section 3). Hardware work continues after the deadline toward the own-robot dataset.

---

## 1. Git: branches and how to sync the laptop

| Branch | What | Who writes |
|---|---|---|
| `main` | everything merged; the server is the only one that pushes here | server |
| `report/final` | snapshot of the report state for the submission (2026-12-06). **Do not commit to it.** | nobody |
| `laptop/h3-calibration` | the laptop's current hardware branch (new arm, H2, H3 plan) | laptop |
| `laptop/codex-handoff` | Codex's history (already merged; read-only) | nobody |

`laptop/h3-calibration` (head `19aab5e`) is **not merged into main yet**. It only tightens safety values
(temporary `tip_z_min` 0.03, `r_max` 0.29) and points `cell.json` at the new calibration; the server
reviewed it on 2026-12-06 and will merge it after H3. Meanwhile, bring the server's work into the laptop
branch (tested on the server: merges with no conflicts):

```powershell
cd C:\Users\shrey\grip_work\robot_ws\repos\grip
git status                          # must be clean; commit laptop outputs first
git fetch origin
git checkout laptop/h3-calibration
git merge origin/main               # no conflicts expected
python -m unittest discover -s hardware/tests -p "test_*.py"   # must pass (no hardware needed)
git push origin laptop/h3-calibration
```

What the merge brings to the laptop that matters there:
- `hardware/sim/twin.py`: jaw collision fix (finger boxes + stiff cube contacts). Sim only; does not touch
  `io_real.py`, `cell.json` or any real-robot code path.
- `hardware/sim/policy_sim.py`, `watch_policy.py`, `review_sim.py`, `fig_sim.py`: sim study tools (server).
- This file, the report, `logs/RUN_COMMANDS.md`.

---

## 2. The report — what is in it and what the owner still has to do

Files: `report/final/main.tex` (+ `main.bib`, `tab_hparam.tex`, `figs/`). Upload bundle:
`report/GRIP_final_report_overleaf.zip` (gitignored; rebuild with the snippet in `logs/RUN_COMMANDS.md` or ask
the server). ICML 2021 template on Overleaf; limit 5–6 pages excluding references; appendices after the
references.

Headline results (all 5-fold grouped CV, cluster-bootstrap CIs):
- Transformer over frozen DINOv2 features from three cameras, 0.5 s before the close: AUROC **0.940**
  [0.913, 0.965] on 1,400 eligible closes; **0.845** on 144 human-labeled real attempts; **0.909** on 606
  closes from three external datasets used once after freezing. Midterm recipe: 0.706.
- Automatic labels (3 labeling functions + Dawid–Skene) vs. 181 held-out human decisions: accuracy 0.983,
  κ 0.934.
- Wrist camera alone 0.928; without it 0.696. Multi-view LogReg within 0.025 of the transformer.
- Honest number on real attempts only: ~0.82–0.85.
- Error analysis (blind): 9/15 false positives are cubes centred at prediction time that slip at the close.
- Sim (Appendix "Learned-Policy Rollouts"): ACT trained in the twin, 646 closes (283 held); GRIP 0.849,
  LogReg 0.833, geometry oracle 0.927; 43/73 GRIP false positives predictable from exact geometry, 30/73
  decided at contact. Figure `figs/fig_sim_examples.pdf`.
- Usefulness framing (Introduction + Limitations): post-close sensing already detects failure; GRIP's value
  is the lead time before the close (abort / back off / retry; runtime monitor for learned policies; operator
  alerts; picking throughput; finding policy failure modes). Not yet shown: that acting on it raises success.

**Owner checklist before submitting (not doable by Claude):**
1. Compile on Overleaf and check the page count (main text ≤ 6 pages before the references). If it is over,
   cut the sentence on operators / picking in the first Introduction paragraph first.
2. `main.tex` line 23: replace `Shreyash T.` with the full names of all group members.
3. Make https://github.com/Shreyash-T02/GRIP public, or share it with the course staff.
4. Check the error-analysis categories in `results/v2/errors_round2/` (the first pass was the assistant's).
5. Confirm the "AI use" paragraph, then delete the `% TODO(owner)` comments.

---

## 3. Hardware sentence in the report (and how to update it)

Appendix "GRIP-Live: Hardware Pipeline" currently says (as of 2026-12-06):

> On the real robot, the joint check passed, but calibration failed: the elbow servo could not lift the
> forearm, because the arm had been assembled from low-torque leader-kit servos. We rebuilt the follower with
> six 1/345 servos, repeated the joint check (all joint directions as in the model) and are now running the
> camera calibration.

If H3 (and maybe H4) passes **before the deadline**, commit and push the run folders to
`laptop/h3-calibration` and tell the server (or the owner) the numbers: `calibrate.py solve` gate values
(reprojection error, tip error) and, for H4, the ruler errors in mm. The sentence can then say "calibration
passed (… mm)". Only bring-up facts go into the report: **no GRIP model results on own-robot data** without a
pre-registration in `splits/` first (CLAUDE.md research rules).

---

## 4. Hardware state on the laptop (from `laptop/h3-calibration`, 2026-12-06)

- **New follower arm.** The old arm turned out to be built from leader-kit servos (1/191, 1/147; only
  shoulder_lift was 1/345), and its elbow could not lift the forearm (H3 aborted 4 times on 2026-12-01; log
  `hardware/runs/elbow_test_20261201`). New arm: all six servos 1/345 (model 777, Phase 12 / Max_Volt 8.0),
  bench-tested first (`hardware/tools/laptop_diag/bench_*.py`), IDs 1–6 set one at a time, power-cycled, full
  `lerobot-calibrate` into `config/calibration/newarm_20261206` (spans within 5 % of the old arm).
  `cell.json` points there.
- **Old calibrations are history only:** `verified_20261128T031737Z`, `elbowswap_20261201`. Never write them
  to the motors.
- **H2 on the new arm passed** (`hardware/runs/joint_check_20261206_155216`): all five signs +1, gripper 0 =
  closed. In a near-full-reach pose shoulder_lift stayed ~10° off after its test (gravity load; watch lift
  tracking in H3).
- **shoulder_pan offset** re-measured with the arm pointing straight forward: 18.6° (`laptop_diag/pan_forward.py`;
  old arm −23.2). **wrist_roll offset (5.7°) is still the old arm's value**; calibrate.py does not solve it.
  Re-measure before grasps.
- **D415** re-measured at rest with `laptop_diag/cam_from_marker.py`: camera at (0.288, −0.385) in the base
  frame, 41.4 cm above the table, tilt 47°, axis hits the table at x = 0.229. `nominal_pos` in cell.json
  updated. **Do not move the D415 from now on** (moving it invalidates the calibration).
- **H3 plan** (`hardware/config/calib_poses.json`): 60 poses, compact start, nearest-neighbour order; the sim
  collect 60/60 + solve passes all gates.
- **D435 (wrist)**: serial 927522073127, not in cell.json yet. Needs USB 3 cables: with both cameras on USB
  2.1 the D415 drops to ~1 fps. Not mounted on the wrist yet.
- **Temporary safety values (H3 only)** in cell.json: `tip_z_min` 0.03 (normal 0.006) and `r_max` 0.29
  (normal 0.34). Both are *stricter* than normal.
- **Voltage**: bus 7.2–7.4 V idle; wrist_roll single 6.2–6.4 V samples are the known sensing glitch handled by
  `grip_live/voltage.py`. Open: measure the wrist voltage with a meter.

---

## 5. Next steps on the laptop, in order (each gate must pass before the next)

Before every step that moves the arm: the person says they are at the robot, a hand near the power switch,
and says yes to that specific run. Tell them what will move first. Any abort disconnects → torque off → the
arm drops: ask them to support it.

1. **Sync + tests** (section 1). No motion.
2. **H3 camera + kinematic calibration (new arm).** Plan is done; do not re-plan unless the D415 or the
   marker moved.
   ```powershell
   python hardware/calibrate.py collect --speed 10   # 60 poses; type 'go'; slow first run
   python hardware/calibrate.py solve                # must print PASS for every gate
   python hardware/calibrate.py verify               # look at runs/calib_*/verify_overlay.jpg
   python hardware/calibrate.py apply                # writes config/calib_d415.json + joint offsets
   python hardware/calibrate.py collect --speed 10; python hardware/calibrate.py solve   # 2nd round: corrections ~0
   ```
   - A FAIL with huge residuals → a sign is wrong (back to H2). A size FAIL → measure the printed marker
     (36 mm black square).
   - Commit + push `hardware/runs/calib_*` and `hardware/config/` to `laptop/h3-calibration` (no room images).
   - `collect` only writes `calib_data.npz` at the end; an abort loses the run.
3. **Restore the two temporary values** (`tip_z_min` 0.006, `r_max` 0.34) — only after H3 passed and only
   with the owner's explicit OK. This returns to the original documented values, never above them; the
   `_doc_*_TEMP` notes in cell.json record why. Never raise any limit beyond the values that were in
   `main`'s cell.json.
4. **Touch test**: fingertip to 5 points 2 cm above marked table spots, error by ruler (< 5 mm).
5. **H4 cube localization**: `python hardware/localize.py --watch`; cube on 3–4 ruler-measured spots, x/y
   error < 5 mm, yaw sensible, `table` within a few mm of 0. Commit `hardware/runs/cube_*`.
6. **Before grasps**: re-measure the wrist_roll offset; mount the D435 on USB 3 and put its serial into
   cell.json (then the recorder records it automatically).
7. **H5 grasps**: `python hardware/grasp_executor.py --n 5 --no-pert --speed 15` (nominal, slow, watch each),
   then `--n 30` with perturbations. Check `vision_held` against what you saw; set `grasp.grip_empty_max` from
   `grip_hold` of held vs empty closes. Tune perturbations to ~50 % held (session-0 rule).
8. **After that** (post-deadline): the own-robot dataset (ROADMAP §3: ≥1,000 trials in sessions of 50,
   session-level held-out split). **Pre-register in `splits/` before running any GRIP model on it.**

---

## 6. Rules recap (full text in CLAUDE.md)

- Commits: plain messages by the owner; **no Co-Authored-By / AI attribution**. No force-push, no history
  rewrite. Laptop pushes only `laptop/<topic>` branches.
- Never commit secrets, venvs, `runs/*/trials/`, `runs/*/live*`, `runs/LIVE.json`, room images.
- Hardware: every new motion type runs in `--sim` on the server first; first real run slow (`--speed 15` or
  less). Never raise speed / torque / workspace limits. Never replay old goal positions. On any fault, stop.
- Lessons from the new-arm build: **after any ID or calibration write, power-cycle the servos before
  motion** (two "defective" servos were fine after a power cycle). Use the repo tools in `hardware/`;
  `hardware/tools/laptop_diag/` is for diagnosis; `laptop_workspace/` is Codex's archive (read only).
- Voltage: don't lower thresholds, don't add one-sample cutoffs (`grip_live/voltage.py` handles the glitch).

---

## 7. Server-side notes the laptop should know

- **CUDA on the server is down** since an automatic NVIDIA driver update on 2026-12-04 06:17 (kernel module
  580.178 vs libraries 580.196). New GPU jobs fail until an admin reboots; already-running jobs and EGL
  rendering (MuJoCo sim) still work. Nothing for the report needs the GPU any more.
- Sim tools (server, VNC display :3):
  - `hardware/sim/review_sim.py`: replays the sim ACT rollouts with GRIP's out-of-fold predictions, timeline,
    filters for false alarms / missed holds (runs in tmux `grip_review`).
  - `hardware/sim/watch_policy.py`: runs the ACT policy live in the twin (needs CUDA).
  - `hardware/sim/fig_sim.py`: the report's sim figure.
- Every result's command is in `logs/RUN_COMMANDS.md`; pre-registrations in `splits/` (protocol_v2,
  addenda 1–3, amendment to 3, external test).
