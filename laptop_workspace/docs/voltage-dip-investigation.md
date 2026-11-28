# Voltage anomaly investigation

User reported supply at approximately 7.4 V in CV mode.
Read-only 30-second test with all six motors torque off collected 665 samples:
`logs/diagnostics/idle_voltage_20261128T040318Z.json`.

One all-motor voltage read reported wrist_roll=6.2 V, other servos=7.2–7.3 V.
All six current registers and fault statuses were zero in that sample. A direct
wrist-roll read in the same iteration returned 7.3 V; three immediate all-motor
rechecks also returned wrist_roll=7.3 V, within a few milliseconds. No status
fault was recorded in any of the 665 samples. All torque remained off.

This reproduces the outlier without powered motion or integral tuning. It
weakens the sustained whole-supply overload hypothesis but does not establish
whether a real short local rail dip occurred. Plausible remaining causes include
connector/wiring intermittency and servo voltage sensing/reporting artefacts.
Sequential bus reads and a supply display cannot rule out a short transient.

Next physical check: support the arm, turn motor power off, inspect and reseat
wrist-roll and adjacent servo bus plugs without tugging wires, then power back
on and repeat the idle test. Persistent outliers need independent voltage
measurement at the servo, ideally capable of capturing short transients.
Do not filter out low readings or relax the motion voltage guard based on these
results. No motor settings were changed and no automatic sequence was retried.

## Packet audit and cable reseating follow-up

`voltage_packets_20261128T073450Z.json` captured 5,034 voltage samples across
sync, direct SDK single-register, and direct SDK feedback-block reads. All three
methods received low wrist-roll values, including 6.2 V, in successful reply
packets. This is not a LeRobot voltage-conversion artefact.

The user then confirmed reseating the wrist-rotation cable plugs with power off
and restoring power. The subsequent 40-second read-only audit,
`logs/diagnostics/voltage_packets_20261128T073758Z.json`, captured 5,046 samples.
Each of the three read methods still captured 6.3 V. During the low sync sample,
IDs 1–4 reported 7.3 V and ID 6 reported 7.2 V. The low feedback-block sample
reported zero current, zero load, and zero status. All torque was confirmed off
at completion. No settings were changed and no motion was attempted.

Reseating did not eliminate the anomaly. The next discriminating physical check
is a known-good identical cable replacement with motor power off, followed by
the same idle audit. If it persists, independent measurement at the servo supply
with transient capture is needed to distinguish local rail dips from internal
voltage sensing/reporting faults. A steady bench-supply display is insufficient
to distinguish these possibilities.

After the user replaced the wrist-rotation cable with power off, the next
40-second audit (`logs/diagnostics/voltage_packets_20261128T074028Z.json`)
collected 5,049 samples. Wrist-roll still reported 6.2 V in direct and block
reads, and 6.3 V in sync reads. During low sync reads, IDs 1–4 reported 7.3 V
and ID 6 reported 7.2 V. Low block reads reported zero current/load/status.
Torque was confirmed off at completion. Cable replacement did not eliminate
the anomaly; it does not rule out connector/socket or internal power faults.
No cutoff, servo setting, or motion plan was changed. Independent transient
measurement remains necessary to distinguish actual local dips from sensing
or reporting faults.
