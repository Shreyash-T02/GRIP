# Rebuilt calibration candidate

The parent `grip_so101_follower.json` matches the motors exactly, as checked
without writes in `logs/diagnostics/new_calibration_20261128T030133Z.json`.
All motors were off and reported 7.3 V. All six current readings are within
their new recorded ranges; elbow is 3118 with maximum 3122.

This folder contains the paired `cell.json`, `pose_sequence_30.json`,
`rest_pose.json`, `mapping_review.json`, and coordinate-rebase evidence.
The mapping preserves prior provisional physical joint angles using both
changed homing offsets and changed range midpoints. The old mapping's absolute
accuracy is not improved by this algebraic conversion.

The raised planning seed is synthetic, derived from the previous reference
and clipped inward to the new measured ranges with margin. In particular the
old wrist-bend target was beyond the new range. Thirty new poses were generated
and their paths checked. Fifty-seven single-joint steps connect current rest
to the new seed; the first step is wrist rotation. There is no old 0.88-degree
elbow recovery command and no starting-force adjustment in this candidate.

Offline checks: three new tests plus ten existing tests pass, covering coordinate
invariance, all paths, review locks and ideal runtime entry from the new rest.
No powered movement or camera capture was performed during this rebuild.

Execution is deliberately unreviewed. Current model rest has nominal self-contact
and tip height -3.3 mm; only non-worsening contact/escape is checked, not proven
physical clearance. Calibration-pose model tip heights are about 20.0–26.5 cm.
Camera framing, cables, real clearances and updated visual pose matching remain
to be checked before a powered lift. Do not manually flip review flags.

The old default scripts still reference the recovered calibration and must not
be used for this candidate. The positioner supports explicit --config,
--calibration, --plan and --evidence paths for this bundle after review.
Original calibration files and plans have been preserved.
