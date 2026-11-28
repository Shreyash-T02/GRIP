# Elbow rest-start diagnosis

Read-only settings capture: `logs/diagnostics/rest_servo_20261128T024847Z.json`.
Powered retry: `data/calibration/positioned_20261128T024724394297Z/motion_diagnostics.json`.

Elbow minimum startup force is 0 (address 24 byte 0; address 25 also 0).
Shoulder lift has 16; base and wrists have 0. Elbow P=16, I=0, D=32,
dead zones=1 tick, torque limit and maximum torque=1000, status=0.
Firmware reports 3.10. Calibration still matches the recovered file. All torque
was off during this settings capture; no settings were written.

The powered correction requested 3041 -> 3031, or -0.879 degrees. Across 39
samples the encoder stayed at 97.45055 degrees, load was 36, current was 0–1,
and voltage was 7.0–7.3 V. The script verified enabled torque and goal readback.

Waveshare ST memory documentation defines load as output PWM duty cycle in
0.1% units, not measured mechanical load; current is reported in 6.5 mA units.
Thus the retry reported 3.6% drive and 0–6.5 mA. These are servo feedback values,
not independently measured current or force. Zero integral gain supplies no
integral correction to a persistent position error. The leading hypothesis is
insufficient small-error drive to overcome rest-position friction/load, not a
proven failed motor or overload. Mechanical resistance remains possible.

Historical evidence is mixed: `elbow_flex_startup_trial_first.json` records
movement with temporary starting force 16, but `elbow_flex_failed_near_limit.json`
records a failed similar trial. Simply restoring 16 is not a demonstrated fix;
its documented minimum is 1.6%, below the current 3.6% reported output.

Register-width caveat: installed LeRobot lists minimum startup force as two
bytes at address 24. Waveshare's ST table defines one byte at 24 and integral
limit at 25. Read-only diagnostics record both bytes separately. Any future
tuning must preserve address 25, restore changes, and verify the firmware map.
Do not use the old motion script unchanged: it loads the superseded calibration.

Next causal test should be an isolated, bounded elbow effort experiment with
position/current/load logging and explicit restoration, ending before the rest
lift continues. Do not loosen the 0.3-degree check to hide the lack of movement.

Reference: https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation
