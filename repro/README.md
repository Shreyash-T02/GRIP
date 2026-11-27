# Reproducing the v2 offline study

Three commands rebuild every v2 number from raw video in a **clean clone** and check it against the committed
results. They take about 1.5 h on one GPU.

```bash
bash repro/reproduce.sh ~/grip_repro_home                         # clone from GitHub, run the whole pipeline
~/lerobot-env/bin/python repro/compare.py ~/grip_repro_home/grip    # regenerated vs committed -> repro_report.md
~/lerobot-env/bin/python tests/run_tests.py --root ~/grip_repro_home/grip   # T2-T7 on the regenerated outputs
```

**Prerequisites:**
- the raw datasets in `~/grip/datasets/`, from `pipeline/download_sources.py 1` and `... 2`
  (6.5 GB, pinned Hugging Face revisions);
- `~/lerobot-env` (`logs/requirements-linux.txt`).

**How it is isolated:**
- The pipeline scripts use `~/grip` as their root, and the frozen label rules are hashed in
  `splits/labels_v2_freeze.json`, so they are not edited. Instead `reproduce.sh` sets `HOME` to the work
  directory, so `~/grip` *is* the clone.
- Committed outputs are moved to `*_ref` first, so every step recomputes instead of skipping.

**Pipeline order** (one log per step in `repro_logs/`):
1. audit_sources
2. segment_alkatt
3. gripper_rule
4. vision_detect (+ `--pre`)
5. vision_rule
6. timing_rule
7. label_model
8. label_audit (dev, holdout)
9. features_v2
10. train_v2 (folds, check, grid, metrics)
11. attempt_detector
12. extras_v2 (A1–A7)
13. error_analysis_v2
14. figures_v2

**Not re-run:**
- The dataset download. It is pinned and checked by `audit_sources`.
- The midterm human labeling. Its output, `annotations/gold_v2.csv`, is an input here.
- The two exploratory folders, `results/v2/exploratory` and `results/v2/regress`. They were made by hand and
  are not used by any reported number.

**Pass criteria** (`compare.py`):

| What | Criterion |
|---|---|
| Segmentation, labels and folds | identical |
| Frame indices, joint state and actions | identical |
| Image features | cosine ≥ 0.999 per frame (GPU fp16) |
| Headline AUROCs | within ±0.005 |
| Every pre-registered run | within 0.01 |
