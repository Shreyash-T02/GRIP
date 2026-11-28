# Individual joint test status

- Base: smooth small profile test confirmed; visual direction confirmation remains pending.
- Shoulder (ID 2): manual movement and powered test identify the joint. Increasing raw position moved toward folding in the 3 degree test. Subsequent midrange 10 degree out-and-back reached both encoder targets exactly; user confirmed smooth both ways. Torque off and settings restored. This does not validate the full range or coordinated motion.
- Elbow: smooth at mid-travel but target undershoot unresolved; temporary starting-force change restored.
- Wrist bend (ID 4 verified by passive movement): smooth but target undershoot unresolved. Temporary starting force, P=24, and bounded I=1 trials restored. Further tuning deferred at user request.
- Wrist rotation: smooth; a reported 6.3 V sample interrupted return monitoring. Later idle voltage recovered. Power issue not resolved.
- Gripper: very smooth; outward motor travel about 2.7 degrees, return error about 1.1 degrees. User confirmed the increasing command opened the jaws; gripper direction matches config.

All tests disabled torque afterward and restored temporary settings. Full-range movement, full GRIP trajectories, joint signs, and camera extrinsic calibration have NOT been validated. jointmap.verified remains false. Continue with read-only pose comparison, then explicit direction checks before autonomous motion.

User confirmed the read-only folded encoder pose resembles the real arm. This is an overall pose check, not complete joint sign or workspace validation. Remaining next step: raise and support the arm by hand, then verify individual arm-joint directions before coordinated motion.
