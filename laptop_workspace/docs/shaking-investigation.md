# Shaking investigation - base and shoulder profile tests passed

Base and shoulder movement was visible but the user reported shaking throughout. Encoder target checks alone do not establish smooth or safe mechanical motion.

## Observations

- All six motors had torque off during inspection.
- PID: P=16, I=0, D=32, matching this installed LeRobot version's defaults.
- Voltage at rest: approximately 7.3 V. This is not a measurement under load.
- Temperature at rest: 31â€“33 C.
- Base and shoulder status registers: 0 when inspected.
- Running acceleration and speed registers: 0. Per vendor documentation, acceleration 0 means maximum acceleration; both motors' phase settings select maximum speed at speed 0.
- Shoulder phase: 12; acceleration multiplier: 1.
- Base phase: 76; acceleration multiplier: 100. This difference has not been explained or changed.
- Shoulder feedback recorded small steps; this does not exclude mechanical vibration or faster oscillation between samples.

## Prepared next experiment

Use one shoulder target per travel segment with the servo's built-in profile, instead of streaming tiny target changes. Proposed temporary settings: acceleration 1 and speed 50 with the observed speed-unit phase. Keep the 3 degree travel limit. Monitor voltage, status and position, then disable torque and restore the two settings.

The prepared script has only been checked without execution. It is a diagnostic candidate, not a confirmed fix. No PID, voltage protection, phase, acceleration multiplier, or calibration changes have been made.

## Needed before proceeding

Ask for power-supply voltage/current-limit settings and whether CC/current limiting appears during shaking. Check that mounting, motor horns and cables are secure/free with power off before investigating mechanical causes. Confirm support and clearance immediately before a new powered test.

## Source

https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation


## Update: 0.6.1 profile retests

Both the base and shoulder were smooth according to the user when tested with single segment targets, nonzero built-in acceleration (1), and speed limit (50 ticks/s), moving about 3 degrees out and back. Torque was disabled and the temporary settings restored afterward. Shoulder voltage samples stayed at 7.3 V and status stayed 0. The user reported a 7.4 V supply capable of 10 A, but did not separately confirm the adjustable current limit or CC indication.

This supports the command/profile method as a contributor; it does not isolate software version, command timing, and servo profiling individually. No PID or phase tuning was needed. GRIP's local laptop configuration now reapplies the successful two-motor profiles on connection. The other joints and complete trajectories remain untested. The original streamed-step script has been retired.
