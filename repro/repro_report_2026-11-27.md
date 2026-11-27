# Reproduction report

Run 2026-11-27 from a clean GitHub clone (f45f2ee + the train_v2 --frac fix c59cc6e), GPU0, ~45 min of compute.

clone `/home/thorats/grip_repro_home/grip` vs reference `/home/thorats/grip` (committed files from the clone's *_ref copies; features from the reference repo)

| check | result | detail |
|---|---|---|
| segment: alkatt_attempts.csv | PASS | 0 differing cells, max abs diff 0.00e+00 |
| segment: alkatt_positions.csv | PASS | 0 differing cells, max abs diff 0.00e+00 |
| segment: alkatt_triage.csv | PASS | 0 differing cells, max abs diff 0.00e+00 |
| segment: protocol params/thresholds/position match | PASS | identical |
| labels: gripper_rule.csv | PASS | label columns ['rule']: 0 differ; numeric max abs diff 0.0e+00 |
| labels: vision_rule.csv | PASS | label columns ['rule']: 0 differ; numeric max abs diff 0.0e+00 |
| labels: timing_rule.csv | PASS | label columns ['rule']: 0 differ; numeric max abs diff 0.0e+00 |
| labels: labels_v2_auto.csv | PASS | label columns ['label', 'gripper', 'vision', 'timing']: 0 differ; numeric max abs diff 0.0e+00 |
| labels: attempt_detector.csv | PASS | label columns ['is_attempt']: 0 differ; numeric max abs diff 0.0e+00 |
| labels: vision_boxes.parquet (OWLv2 boxes, fp16 GPU) | PASS | 153819 vs 153819 boxes |
| labels: vision_boxes_pre.parquet (OWLv2 boxes, fp16 GPU) | PASS | 12085 vs 12085 boxes |
| features: frame_idx | PASS | (1830, 16) |
| features: valid | PASS | (1830, 16) |
| features: state | PASS | (1830, 16, 6) |
| features: action | PASS | (1830, 16, 6) |
| features: dino_b14 | PASS | cosine per frame: min 1.00000, median 1.000000 |
| features: resnet18 | PASS | cosine per frame: min 1.00000, median 1.000000 |
| folds_v2.csv | PASS | 0 differing cells, max abs diff 0.00e+00 |
| headline AUROC tmv_h0.5 | PASS | 0.9404 vs 0.9404 (+0.0000) |
| headline AUROC logreg_mv_h0.5 | PASS | 0.9159 vs 0.9159 (+0.0000) |
| headline AUROC logreg_mid_h0.5 | PASS | 0.7064 vs 0.7064 (+0.0000) |
| headline AUROC mlp_mid_h0.5 | PASS | 0.6663 vs 0.6663 (+0.0000) |
| headline AUROC constant_h0.5 | PASS | 0.4704 vs 0.4704 (+0.0000) |
| all pre-registered runs AUROC within 0.01 | PASS | 34/34 runs, max |diff| 0.0000 (constant_h0.25), median 0.0000 |

## Every numeric result file (max abs difference over numeric cells)

| file | rows | max abs diff | note |
|---|---|---|---|
| label_audit/disagreements_dev.csv | 6 | 0.0000 | |
| label_audit/disagreements_holdout.csv | 6 | 0.0000 | |
| v2/addendum/a1_attempt_sensitivity.csv | 13 | 0.0000 | |
| v2/addendum/a2_calibration.csv | 4 | 0.0000 | |
| v2/addendum/a3_repeated_cv.csv | 20 | 0.0000 | |
| v2/addendum/a3_repeated_cv_summary.csv | 4 | 0.0000 | |
| v2/addendum/a4_generalization.csv | 12 | 0.0000 | |
| v2/addendum/a5_label_quality.csv | 14 | 0.0000 | |
| v2/addendum/a7_utility.csv | 12 | 0.0000 | |
| v2/check/check_constant.csv | 1400 | 0.0000 | |
| v2/check/check_logreg_mid.csv | 1400 | 0.0000 | |
| v2/check/check_logreg_mv.csv | 1400 | 0.0000 | |
| v2/check/check_tmv.csv | 1400 | 0.0000 | |
| v2/errors/by_first_attempt.csv | 2 | 0.0000 | |
| v2/errors/by_group.csv | 26 | 0.0000 | |
| v2/errors/by_label_agreement.csv | 2 | 0.0000 | |
| v2/errors/by_set.csv | 4 | 0.0000 | |
| v2/errors/calibration.csv | 10 | 0.0000 | |
| v2/errors/errors_top.csv | 40 | 0.0000 | |
| v2/exploratory/label_source_ablation.csv | | | not regenerated (exploratory, run by hand) |
| v2/exploratory/logreg_mv_h0.5_labgripper.csv | | | not regenerated (exploratory, run by hand) |
| v2/exploratory/tmv_h0.5_cams2_labgripper.csv | | | not regenerated (exploratory, run by hand) |
| v2/exploratory/tmv_h0.5_labgripper.csv | | | not regenerated (exploratory, run by hand) |
| v2/exploratory/tmv_h0.5_labvision.csv | | | not regenerated (exploratory, run by hand) |
| v2/gold.csv | 68 | 0.0000 | |
| v2/metrics.csv | 34 | 0.0000 | |
| v2/paired.csv | 10 | 0.0000 | |
| v2/regress/constant_h0.5.csv | | | not regenerated (exploratory, run by hand) |
| v2/regress/logreg_mv_h0.5.csv | | | not regenerated (exploratory, run by hand) |
| v2/regress/tmv_h0.5.csv | | | not regenerated (exploratory, run by hand) |

**Overall: PASS**
