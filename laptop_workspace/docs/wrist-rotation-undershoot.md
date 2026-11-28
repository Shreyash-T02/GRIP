# Wrist rotation isolated trial

The automatic sequence stopped with wrist rotation 0.498 degrees short of
target, outside the 0.3-degree entry tolerance. Baseline readback confirmed
P=16, I=0, D=32, minimum startup force=0, torque limit=1000 and no status fault.

The user authorized an isolated supported trial with settings restored after.
From the measured position, +4 degrees failed the model self-contact check;
+3 degrees passed and was selected. Only motor ID 5 was powered. I=1 and
integral limit=16 were applied temporarily, with torque capped at 100 (10%),
acceleration=1 and velocity=50. Other gains and protections were unchanged.

The test at 2026-11-28 03:56 UTC moved raw 2079 -> 2113 (2.989 degrees), reached
the exact encoder target and held it for ten consecutive samples with zero
measured variation. All original settings were restored, baseline parameters
were unchanged, and all six motors were verified off. No return movement ran.

Result: `data/calibration/wrist_roll_integral_20261128T035647678435Z/result.json`.
Script: `scripts/calibration/test_wrist_roll_integral.py` (offline by default).

This supports bounded integral correction as a candidate fix for this pose.
User-observed smoothness and performance over the full sequence remain to be
validated. The automatic launcher now supports `--wrist-roll-integral` for this
rotation trial; `--wrist-integral` independently adjusts wrist bend. The user
confirmed the isolated rotation was smooth. Combined physical retry was blocked
by a running `lerobot-calibrate` process owning COM8. Confirm calibration again
after that process exits before attempting the combined run.

Post-run audit found a reported voltage minimum of 6.2 V, below the diagnostic
6.5 V floor. The health check read voltage separately and did not catch that
sample. Recorded-sample voltage/status now also trigger a stop. Although the
encoder target passed, this was not a clean overall trial: investigate supply
or telemetry transients before adopting the tuning for the full sequence.
