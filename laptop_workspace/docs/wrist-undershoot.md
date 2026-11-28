# Wrist bend undershoot investigation

Motor ID 4 was verified by passive wrist movement (26.1 degrees versus less than 0.5 degrees on other IDs). Command read-back and enabled torque were verified during powered tests. Voltage stayed near 7.3 V and no status fault was reported.

The P=24 diagnostic settled at exactly 16 ticks of error (about 1.4 degrees), with zero reported velocity for the final second. Reported load duty was 90 (9%), below the configured 500 (50%) torque limit. This is evidence of a persistent small-error equilibrium, not proof of a specific mechanical or control cause. A torque-cap increase is not justified by these readings.

P is restored to 16; I=0, D=32. Startup-force=16 did not reliably help and was restored to zero. No wrist tuning change has been saved as a fix.

Prepared next trial: P=16 unchanged, I=1, integral limit=16, 3 degree travel, nonzero speed/acceleration, five seconds settling per segment, half-degree endpoint criterion. This is a bounded experiment, not manufacturer-recommended tuning or a confirmed fix. Temporary I/limit settings must be restored after torque is disabled. Observe physical smoothness and encoder accuracy before adopting any setting.

Register reference: https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation (I address 23; integral limit address 25, one byte).

## Latest isolated trial, 2026-11-28 03:28 UTC

With verified calibration `verified_20261128T031737Z`, the supported wrist-only
test used I=1, integral limit=32, temporary torque cap=200 (20%), acceleration=1,
and velocity=50. P=16, D=32 and minimum startup force=0 were unchanged.
The target was 2913 -> 2867 (4.044 degrees inward). It reached and held within
0.3 degrees for ten samples, with final error 0.264 degrees and zero measured
span across those ten samples. This supports bounded integral correction as a
candidate for small-error undershoot in this pose; it is not validation across
all poses or payloads. User observation of smoothness is still pending.

All original settings were restored and all six torque states verified off.
No persistent tuning fix was installed. No return motion or full lift ran.
Full record: `data/calibration/wrist_integral_20261128T032834878030Z/result.json`.
