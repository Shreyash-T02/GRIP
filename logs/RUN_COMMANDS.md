# GRIP validated run commands (EXEC-1 §3 equivalents)
Env: `source ~/lerobot-env/bin/activate; cd ~/grip; export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8`

| EXEC-1 subcommand | Actual command | Status |
|---|---|---|
| (download) | `nice -n 10 python pipeline/download_sources.py 1` then `... 2` | done 2026-11-02 23:06, 6.6 GB |
| audit-sources | `nice -n 10 python -I pipeline/audit_sources.py` -> `configs/sources.json` | done; all checks pass except smolS ep32 video span +50 frames (flagged `video_mismatch`, excluded) |
| segment | `nice -n 10 python pipeline/segment_alkatt.py` -> `annotations/alkatt_attempts.csv` (+ `_triage`, `_positions`), `splits/protocol.json` | done |
| preview | `nice -n 10 python -I pipeline/preview.py camera` ; `... groups <camera>` -> `annotations/previews/` | camera done |
| grouping audit | splits/grouping_audit.csv written from protocol.json pose match + visual group sheets | done |
| label (pilot) | `python -I pipeline/label_tool.py serve --mode pilot` (tmux `grip_midterm:label`, http://localhost:8765, 127.0.0.1 only) | done 23:47 (after UI fix + reset; 10/10: fail 6, success 3, excl 1) -> labels_pilot.csv |
| freeze | `python -I pipeline/label_tool.py freeze` (after pilot; writes splits/protocol.sha256) | done 23:48, sha256 357c5225…; change P1 = rule clarification only |
| prerender | `python -I pipeline/label_tool.py prerender --n 1412 --procs 4` (after freeze; ~20 min, ~1.6 GB) | running 23:50 tmux grip_midterm:prerender, logs/prerender.log |
| label | `python -I pipeline/label_tool.py serve --mode label` | server up 23:50 (tmux grip_midterm:label); owner labels Tue 09:00 |
| recheck-labels | `python -I pipeline/label_tool.py serve --mode recheck` | pending |
| adjudicate-labels | `python -I pipeline/label_tool.py serve --mode adjudicate` then `python -I pipeline/label_tool.py export` | pending |
| status | `python -I pipeline/label_tool.py status` | — |
| reset pilot | `python -I pipeline/label_tool.py reset --mode pilot` (voids earlier pilot labels, kept in log) | used 23:3x |
| features | `CUDA_VISIBLE_DEVICES=0 nice -n 10 python -I pipeline/features.py` -> `features/` (resnet18_t0, img224_t0, state_t0, action_win24, attempts_index.csv, crop_check.png, manifest.json) | done 23:58, 1830 attempts, 83 s on GPU 0; crop check pending owner OK |
| crop check | owner OK of features/crop_check.png | approved 2026-11-03 10:14; main labeling started |
| folds + core runs 1-4 + metrics | `nice -n 10 python -I pipeline/train_core.py all` (labels_final.csv -> splits/class_by_group.csv, folds.csv, folds_meta.json; runs/core/oof.csv, selection.csv, inner_cv.csv, sanity.json, metrics.csv, paired_diffs.csv, confusion.txt, error_sample.csv, metrics_meta.json). `folds` refuses to overwrite frozen folds.csv without --force | written 2026-11-03 10:15; dry run on 250 synthetic random labels (scratchpad) OK: k=5, all sanity pass, models ~chance as expected for random labels, 48 s CPU (8 threads) |
| A2 review | `python -I pipeline/label_tool.py serve --mode review` (215 early fails: K = real attempt, 1 = not_attempt; splits/amendment_A2.json), then recheck -> adjudicate -> export | started 2026-11-03 19:2x |
| recheck / adjudicate | `serve --mode recheck` then `--mode adjudicate` | done 2026-11-03: 27/36 agree (kappa 0.55), 9 adjudicated; owner declined review of 52 later fails (splits/amendment_A3.json) |
| export | `python -I pipeline/label_tool.py export` | done 21:24: fail 99, success 49, exclude 623; labels_initial.csv unchanged since pre-recheck backup |
| folds | `nice -n 10 python -I pipeline/train_core.py folds` | done 21:24: k=5, seed 467, full_binary_evaluation |
| validate folds | `nice -n 10 python -I pipeline/validate_folds.py` -> splits/folds_validation.json, logs/validate_folds.log | all pass; awaiting owner OK before training |
| core runs + metrics | `CUDA_VISIBLE_DEVICES="" nice -n 10 python -I pipeline/train_core.py run` then `metrics` | done 21:27 after owner OK; 28 s + 15 s CPU; sanity all pass; no model beats constant on bacc (CIs include 0); results backed up in backups/results_core_* |
| error review | `nice -n 10 python -I pipeline/error_review.py serve` (tmux grip_midterm:label, 127.0.0.1:8765) -> runs/core/error_review.{jsonl,csv,md} | started 21:3x; owner reviewing 30 clips |
| export | `nice -n 10 python -I pipeline/export_core.py` -> exports/core/ (rerun after error review) | first bundle 21:3x |
| error review draft | Claude pass in runs/core/claude_draft/ at owner request; owner answers in runs/core/error_review.* unchanged | done; owner to verify |
| report draft | ~/grip/report/grip_midterm_draft.tex + zip; not compiled, no pdflatex on server | draft written; owner to review |

# Tue Nov  3 10:17:35 PM PST 2026 rebuilt report/grip_midterm_draft.zip to include exports/core as grip_core_export/

## Final report — labeling round v2 (started 2026-11-20)
# midterm label log backed up: backups/label_log_midterm_final.jsonl (sha256 cca96f23...), labels_final.csv sha256 26b8f50e...
tmux new-session -d -s grip_final -n label "cd ~/grip && nice ~/lerobot-env/bin/python -I pipeline/label_v2.py serve"
python pipeline/label_v2.py status
python pipeline/label_v2.py export        # -> annotations/labels_v2.csv
# two annotators: A = Shreyash (live server, key in annotations/v2_keys.json), B = friend (offline kit)
python pipeline/offline_kit.py build                 # -> annotations/v2_offline_B.csv + exports/GRIP_labeling_kit_B.zip (200 overlap + 250 pool, 509 MB)
python pipeline/offline_kit.py import grip_labels_B_<...>.json   # merge B's labels (idempotent)
python pipeline/offline_kit.py release               # return B's unlabeled pool clips to the live pool
python pipeline/gripper_rule.py                     # -> annotations/gripper_rule.csv (automatic 2nd annotator)
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 nice -n 10 python -I pipeline/features_v2.py --procs 6   # -> features_v2/ (3 cams x 16 frames, DINOv2-B + ResNet18)

# v2 auto-labeling (2026-11-25): no human labeling; gold = midterm human labels split dev/holdout (splits/gold_v2_split.json)
tmux new-session -d -s grip_final -n detect "cd ~/grip && CUDA_VISIBLE_DEVICES=0 nice ~/lerobot-env/bin/python -I pipeline/vision_detect.py"   # -> annotations/vision_boxes.parquet
tmux ... vision_detect.py --pre   # -> annotations/vision_boxes_pre.parquet (wrist, t_close-1.5..0 s)
python -I pipeline/vision_rule.py; python -I pipeline/timing_rule.py; python -I pipeline/label_model.py   # -> annotations/labels_v2_auto.csv
python -I pipeline/label_audit.py --split dev|holdout   # -> results/label_audit/ ; rules frozen in splits/labels_v2_freeze.json before holdout
# 2026-11-25 result: 1412 eligible -> 184 held / 1216 not / 12 uncertain; holdout acc 0.983 kappa 0.934 (all eligible), 0.966/0.919 (real attempts)
python -I pipeline/train_v2.py folds      # splits/folds_v2.csv (frozen)
python -I pipeline/train_v2.py check      # shuffled-label smoke test -> results/v2/check (all ~0.5 on 2026-11-25)
tmux new-session -d -s grip_final -n train "cd ~/grip && CUDA_VISIBLE_DEVICES=0 nice ~/lerobot-env/bin/python -I pipeline/train_v2.py grid"   # protocol_v2.json runs
python -I pipeline/train_v2.py metrics    # results/v2/{metrics,gold,paired}.csv
# exploratory label-source ablation -> results/v2/exploratory/ (label_source_ablation.csv); train_v2.py run ... --labels gripper|vision
python -I pipeline/error_analysis_v2.py   # -> results/v2/errors/
python -I pipeline/figures_v2.py          # -> report/figs_v2/*.pdf|png (main, horizon, ablation, roc_calibration, label_audit, errors)
tmux ... python -I pipeline/attempt_detector.py; python -I pipeline/extras_v2.py all   # addendum A1-A7 -> results/v2/addendum/

# Final report additions (2026-12-02)
# Addendum 2 (splits/protocol_v2_addendum2.json, committed before running): nested dev-set hyperparameter search for tmv
GRIP_OUTER=0 CUDA_VISIBLE_DEVICES=0 nice -n 10 python -I pipeline/hparam_v2.py dev   # one process per outer fold 0..4 (GRIP_OUTER), -> results/v2/addendum2/dev_scores.csv
python -I pipeline/hparam_v2.py nested    # per-fold selection on dev AUROC -> results/v2/runs/tmv_nested_h0.5.csv
python -I pipeline/hparam_v2.py summary   # -> results/v2/addendum2/{dev_table,dev_marginals}.csv, nested_summary.json
# Manual error analysis round 2 (sampling rule in the script docstring, committed before viewing)
python -I pipeline/error_round2.py        # -> results/v2/errors_round2/{key,sample}.csv + blind sheets; blind_notes.csv = categories written before joining key.csv; analysis.csv = joined
# Report: report/final/main.tex (+ main.bib, figs/, tab_hparam.tex); compile in the course Overleaf template (pdfLaTeX + BibTeX)

## Addendum 3: ACT policy rollouts in sim (2026-12-03; protocol splits/protocol_v2_addendum3.json, committed cbadbe1 before running)
```
export MUJOCO_GL=egl
CUDA_VISIBLE_DEVICES=1 nice -n 10 hardware/.venv-lr/bin/python -I hardware/sim/policy_sim.py demos
CUDA_VISIBLE_DEVICES=1 nice -n 10 hardware/.venv-lr/bin/python -I hardware/sim/policy_sim.py train --tag act100
for c in 5000 10000 20000 30000; do CUDA_VISIBLE_DEVICES=0 nice -n 10 hardware/.venv-lr/bin/python -I hardware/sim/policy_sim.py rollout --tag act100 --ckpt $c; done
hardware/.venv-lr/bin/python -I hardware/sim/policy_sim.py summary      # results/v2/sim_policy/rollout_summary.csv
CUDA_VISIBLE_DEVICES=0 nice -n 10 hardware/.venv-lr/bin/python -I pipeline/sim_grip.py features   # features_sim/
CUDA_VISIBLE_DEVICES=0 nice -n 10 hardware/.venv-lr/bin/python -I pipeline/sim_grip.py eval       # results/v2/sim_policy/{oof,metrics}.csv, summary.json
hardware/.venv-lr/bin/python -I pipeline/sim_grip.py sheets                                         # fp_sheet.png
```
Contingency (protocol) not triggered: 609 eligible closes, 186 held.
Amendment 1 (splits/protocol_v2_addendum3_amend1.json, a398c4c): twin jaw collision fix; the commands above were rerun unchanged
(logs/sim_policy/rerun.sh). First run archived in results/v2/sim_policy_v0_invalid/. Rerun: 646 closes, 283 held.
Watch live: DISPLAY=:3 MUJOCO_GL=egl hardware/.venv-lr/bin/python -I hardware/sim/watch_policy.py --ckpt 20000

### Sim review tool (replay of Addendum 3 rollouts with out-of-fold GRIP predictions; no GPU needed)
    DISPLAY=:3 MUJOCO_GL=egl hardware/.venv-lr/bin/python -I hardware/sim/review_sim.py [--ckpt 20000|all] [--filter all|fa|miss|ok]

### Report figure: sim examples (Appendix app:simpol)
    MUJOCO_GL=egl hardware/.venv-lr/bin/python -I hardware/sim/fig_sim.py

## Part B: world-model study (report Section "Do imagined futures help?"; branch wm/w0, protocol splits/protocol_wm*.json)
```
# W5 fine-tune on external sets only (gate failed; amendments 1, 2, 5)
CUDA_VISIBLE_DEVICES=0,1 XLA_PYTHON_CLIENT_PREALLOCATE=false ~/ext/visionary/.venv/bin/python -I worldmodel/w5_data.py
CUDA_VISIBLE_DEVICES=0,1 XLA_PYTHON_CLIENT_PREALLOCATE=false ~/ext/visionary/.venv/bin/python -I worldmodel/w5_finetune.py --out ~/ext/ckpt/w5/run1 --batch 4 --steps 6000
# W3 interim (amendments 4, 6): real-frame features, zero-shot imagination K=1 (real and zero actions), features, LPIPS, evaluators
hardware/.venv-lr/bin/python -I worldmodel/wm_features.py real
for c in real zero; do for g in 0 1; do CUDA_VISIBLE_DEVICES=$g ~/ext/visionary/.venv/bin/python -I worldmodel/imagine.py --wm zs --cond $c --K 1 --shard $g/2 & done; wait; mv worldmodel/cache/imag/zs_$c worldmodel/cache/imag/zs_${c}_k1; done
for r in zs_real_k1 zs_zero_k1; do hardware/.venv-lr/bin/python -I worldmodel/wm_features.py imag --run $r; ~/ext/visionary/.venv/bin/python -I worldmodel/video_metrics.py --run $r; done
for m in M0 M1 M4 C1; do hardware/.venv-lr/bin/python -I worldmodel/evaluate.py run --model $m; done
hardware/.venv-lr/bin/python -I worldmodel/evaluate.py run --model M3 --imag zs_real_k1
hardware/.venv-lr/bin/python -I worldmodel/evaluate.py run --model M2 --imag zs_real_k1
hardware/.venv-lr/bin/python -I worldmodel/evaluate.py run --model M3 --imag zs_zero_k1
hardware/.venv-lr/bin/python -I worldmodel/interim_report.py --wms zs        # -> results/wm/w3/interim_k1.json (all numbers in the section)
hardware/.venv-lr/bin/python -I worldmodel/fig_wm.py zs_real_k1               # world-model example figure
# simulation figures (GRIP-Live appendix)
MUJOCO_GL=egl hardware/.venv-lr/bin/python -I hardware/sim/fig_twin.py
MUJOCO_GL=egl hardware/.venv-lr/bin/python -I hardware/grasp_executor.py --sim --n 3 --sim-wrist --no-live --seed 0
hardware/.venv-lr/bin/python -I hardware/sim/fig_live_sim.py hardware/runs/sim/grasp_20261207_203403 1 2
```
