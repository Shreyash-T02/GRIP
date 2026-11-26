# GRIP — grasp-outcome prediction before the gripper closes (SO-101)

GRIP predicts, half a second before an SO-101 arm closes its gripper, whether the grasp will hold the cube.

- **Offline study:** on public LeRobot eval recordings (ACT / SmolVLA, 1,412 closes), with fully automatic labels.
  A temporal multi-view transformer on frozen DINOv2 features reaches AUROC 0.94 on all closes and ≈ 0.85 on
  real grasp attempts. The earlier side-camera baseline scores 0.61.
- **GRIP-Live (in progress):** the same predictor running live on our own SO-101 with RealSense D415 + D435
  cameras, to abort predicted failures and retry.

**Start with [HANDOFF.md](HANDOFF.md)**: full status, results, file map, setup and next steps.

| Folder | What |
|---|---|
| `pipeline/` | offline study (labels, features, models, analyses, figures) |
| `splits/` | frozen folds and pre-registration protocols |
| `results/`, `report/` | metrics, predictions, figures, midterm report |
| `hardware/` | GRIP-Live: sim twin, kinematics, safety, joint check, calibration |
| `logs/RUN_COMMANDS.md` | exact command for every result |

Quick start on the robot laptop: see HANDOFF.md §5.3.
