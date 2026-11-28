# A3: external test E1 (frozen v2 pipeline on untouched Alkatt sets)

Pre-registered in `splits/protocol_v2_external.json` (commit 7b83812, 2026-11-27 18:36, **before** the data was downloaded).
Run: `bash repro/external.sh` (isolated HOME; frozen label scripts hash-checked; models trained only on the 1,400
eligible study attempts by `train_v2.run_tmv` / `run_sklearn`, external rows = a fold training never uses).

## Data
| Set | Repo (revision) | Episodes | Attempts | Eligible (success/fail) | Held |
|---|---|---|---|---|---|
| act100S | Alkatt/eval_act_100k_..._SEEN_POSITIONS_20251121 (c2482fc1) | 130 | 343 | 216 | 101 |
| smolU | Alkatt/eval_smolval_..._UNSEEN_POSITIONS_20251120 (178b7179) | 130 | 383 | 265 | 57 |
| act19 | Alkatt/eval_act_..._FORMAL_20251119 (abc2d80a) | 50 | 172 | 125 | 17 |
| **E1** | | **310** | **898** | **606** | **175 (29 %)** |

**Caveat (registered):** the cube positions are the same position families as in training. E1 tests new episodes,
new policy checkpoints and new policy × position combinations (SmolVLA was never seen at U positions). It does **not**
test new cube positions.

## Labels (frozen rules, no human check on E1)
| | Study | E1 |
|---|---|---|
| gripper = vision (both decided) | 0.989 (n = 1,199) | 0.965 (n = 513) |
| all three rules agree | 0.744 | 0.823 |
| uncertain | 12 / 1,412 | 15 / 621 |

The label rules agree on E1 about as well as on the study data, so the labels look usable. There are proportionally
more successes (29 % vs 13 %).

## Results (`metrics_external.csv`, `paired_external.csv`; 95 % CI = cluster bootstrap over (set, block), 31 clusters, B = 2000)
| Run | E1 AUROC [95 % CI] | Internal CV (study) | act100S | smolU | act19 |
|---|---|---|---|---|---|
| **tmv_h0.5 (primary)** | **0.909 [0.819, 0.966]** | 0.940 | 0.922 | 0.981 | 0.719 [0.38, 0.94] |
| tmv wrist only | 0.933 [0.880, 0.971] | 0.928 | 0.912 | 0.977 | 0.851 |
| logreg_mv | 0.914 [0.821, 0.968] | 0.916 | 0.935 | 0.973 | 0.786 |
| logreg_mid (midterm recipe) | 0.574 [0.459, 0.690] | 0.706 | 0.704 | 0.513 | 0.477 |
| constant | 0.500 | 0.500 | | | |

| Paired AUROC difference | Δ [95 % CI] |
|---|---|
| tmv − logreg_mid | **+0.335 [+0.229, +0.451]** |
| tmv − logreg_mv | −0.005 [−0.032, +0.022] |
| tmv − tmv wrist-only | −0.024 [−0.071, +0.006] |

Other metrics for tmv on E1: balanced accuracy 0.863, Brier 0.133, ECE 0.128. As in the study, it is uncalibrated;
the study's Platt fix is not part of this registration.

## Hypotheses
- **H1** (tmv AUROC ≥ 0.85): **met** by the point estimate (0.909). The CI's lower end (0.819) is below 0.85.
- **H2** (tmv > midterm recipe): **met**, +0.335 with the CI well above 0.

## Reading
- The frozen DINOv2 models carry over to untouched episodes with a small drop (0.940 → 0.909). The midterm recipe
  drops much more (0.706 → 0.574).
- The policy shift is handled well. SmolVLA at U positions, a combination never seen in training, gives 0.981.
- As in the study, tmv is not clearly better than multi-view logistic regression, and the wrist camera alone is
  as good as all three cameras.
- act19 (the pilot day, 17 held attempts, 5 clusters) is weak and very uncertain. Nothing was tuned on it. Any look
  at why is exploratory.
- **Limits:**
  - same lab, same cameras, same cube positions;
  - automatic labels without a human check on E1.
  - E2 (same lab, later runs with other cubes/tasks) and E3 (other labs, wrist-only) are the stronger shifts. They
    need a separate registration, and their labels need checking, because the frozen vision query is "a white cube".
