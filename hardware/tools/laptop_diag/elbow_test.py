"""Elbow diagnostic (MOVES THE ELBOW ONLY, 10 deg, slowly). Run only after the user said 'go'.
1. Refuses unless the current pose and the target pose pass the cell.json safety check.
2. Torque on all joints holding the current pose (goal = present), logs 3 s of load/current/status.
3. Elbow ramps 10 deg toward 'extend' (decreasing angle) over 4 s, holds 2 s, ramps back over 4 s, holds 1 s.
   Aborts (holds where it is) if elbow error > 8 deg, any servo Status != 0, or low voltage.
4. Waits for Enter ('support the arm') before turning torque off. Log -> elbow_test_log.json."""
import sys, json, time, statistics
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
HW = Path(r"C:\Users\shrey\grip_work\robot_ws\repos\grip\hardware"); sys.path.insert(0, str(HW))
from grip_live.core import Safety, SafetyError
from grip_live.kin import Arm, load_model
from grip_live.jointmap import JointMap
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

cfg = json.loads((HW / "config" / "cell.json").read_text())
CAL = Path(r"C:\Users\shrey\grip_work\robot_ws\config\calibration\verified_20261128T031737Z")
r = SO101Follower(SO101FollowerConfig(port="COM8", id="grip_so101_follower", calibration_dir=CAL, use_degrees=True))
bus = r.bus
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]; E = "elbow_flex"; STEP = 10.0
jm = JointMap(cfg["jointmap"]); m, d = load_model(); S = Safety(cfg["safety"], Arm(m, d))
log = []


def snap(goal_e):
    t = time.time()
    pos = bus.sync_read("Present_Position")
    raw = {k: bus.sync_read(k, normalize=False) for k in ("Present_Load", "Present_Current", "Status", "Present_Voltage")}
    load = {mn: (v & 1023) * (-1 if v & 1024 else 1) / 10 for mn, v in raw["Present_Load"].items()}   # % (sign bit 10)
    rec = dict(t=t, goal_e=goal_e, pos=pos, load=load, cur_mA={mn: v * 6.5 for mn, v in raw["Present_Current"].items()},
               status=raw["Status"], volt={mn: v / 10 for mn, v in raw["Present_Voltage"].items()})
    log.append(rec); return rec


def check(rec):
    if any(rec["status"].values()): raise RuntimeError(f"servo status flag: {rec['status']}")
    v = rec["volt"]
    if min(v.values()) < 5.5 or statistics.median(v.values()) < 6.5: raise RuntimeError(f"voltage: {v}")
    if rec["goal_e"] is not None and abs(rec["pos"][E] - rec["goal_e"]) > 8: raise RuntimeError(
        f"elbow not following: at {rec['pos'][E]:.1f}, goal {rec['goal_e']:.1f}")


bus.connect()
torque = False
try:
    p0 = bus.sync_read("Present_Position")
    q0 = jm.to_sim([p0[n] for n in NAMES], p0["gripper"]); q1 = q0.copy(); q1[2] -= np.radians(STEP)
    for name, q in (("current pose", q0), ("target pose", q1)):
        try: S.check(q)
        except SafetyError as e: sys.exit(f"REFUSED, {name} fails the safety check: {e} (nothing moved)")
    print("elbow start %.1f deg -> target %.1f deg" % (p0[E], p0[E] - STEP))
    raw0 = bus.sync_read("Present_Position", normalize=False)
    bus.sync_write("Goal_Position", raw0, normalize=False)
    bus.sync_write("Torque_Enable", {mn: 1 for mn in raw0}, normalize=False); torque = True
    t0 = time.time()
    while time.time() - t0 < 3: check(snap(None)); time.sleep(0.05)
    print("holding OK, elbow load %.0f %%, current %.0f mA" % (log[-1]["load"][E], log[-1]["cur_mA"][E]))

    def ramp(a, b, secs):
        n = int(secs * 20)
        for i in range(n + 1):
            g = a + (b - a) * i / n; bus.write("Goal_Position", E, g); check(snap(g)); time.sleep(0.05)
    e0 = p0[E]
    ramp(e0, e0 - STEP, 4.0)
    t1 = time.time()
    while time.time() - t1 < 2: check(snap(e0 - STEP)); time.sleep(0.05)
    ramp(e0 - STEP, e0, 4.0)
    t1 = time.time()
    while time.time() - t1 < 1: check(snap(e0)); time.sleep(0.05)
    print("elbow test PASSED")
except RuntimeError as e:
    print("ABORT:", e)
    try:
        bus.sync_write("Goal_Position", bus.sync_read("Present_Position", normalize=False), normalize=False)  # hold here
    except Exception: pass
finally:
    if log:
        L = np.array([[x["load"][E], x["cur_mA"][E], abs(x["pos"][E] - x["goal_e"]) if x["goal_e"] is not None else 0] for x in log])
        print("elbow max |load| %.0f %%, max current %.0f mA, max error %.1f deg" % (np.abs(L[:, 0]).max(), L[:, 1].max(), L[:, 2].max()))
        print("status flags seen:", sorted({json.dumps(x["status"]) for x in log if any(x["status"].values())}) or "none")
        json.dump(log, open(HERE / "elbow_test_log.json", "w"), indent=0)
    if torque:
        input("SUPPORT THE ARM with your hand, then press Enter to turn the motors off: ")
        try: bus.sync_write("Torque_Enable", {mn: 0 for mn in bus.motors}, normalize=False)
        except Exception as e: print("torque-off error:", e)
    bus.disconnect(disable_torque=False)
    print("motors off" if torque else "nothing moved")
