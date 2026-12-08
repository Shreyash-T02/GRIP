"""Measure the wrist_roll offset (jointmap.offset_deg[4]) with the cube as the reference. calibrate.py cannot see it
(it is absorbed by the marker pose), and the value in cell.json is still the old arm's (5.7).

Per round:
  1. arm at 'observe', D415 finds the cube (colour top-square fit, yaw ~1 deg);
  2. arm goes to the grasp pose with the jaws OPEN, straddling the cube (no closing);
  3. YOU turn the cube by hand until it sits square between the pads (faces parallel to both pads), centred;
  4. arm lifts straight up, back to 'observe', D415 reads the cube yaw again;
  5. error = cube yaw - jaw yaw from FK of the MEASURED joints at step 2 (so pan / roll tracking errors are out),
     mod 90; converted to a roll offset correction with d(jaw yaw)/d(roll) at that pose.
Nothing is written to cell.json: the tool prints the suggested offset_deg[4]; applying it is your call.

  python roll_check.py --sim --true-roll 4   # twin with a 4 deg roll error: must report ~+4
  python roll_check.py                       # real arm, --rounds 2, --speed 10 (deg/s)
Cube within ~20 cm of the base (top-down reach). Writes runs/roll_<time>.json (no images).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HW = Path(__file__).resolve().parent
sys.path.insert(0, str(HW))
from grip_live.core import load_cfg, Controller  # noqa: E402
from grip_live import rest  # noqa: E402
from grip_live.grasp import plan_grasp, grasp_tip_min, PlanError, GRIP_OPEN, GRIP_CLOSED  # noqa: E402
import localize as L  # noqa: E402


def w90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def jaw_yaw(arm, q5):
    R = arm.fk(np.asarray(q5[:5], float))[1]; return float(np.arctan2(R[1, 2], R[0, 2]))   # closing axis (site z)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--true-roll", type=float, default=0.0, help="sim only: roll offset error to inject [deg]")
    ap.add_argument("--rounds", type=int, default=2); ap.add_argument("--speed", type=float, default=10.0)
    ap.add_argument("--frames", type=int, default=5)
    a = ap.parse_args(); a.no_arm = False; cfg = load_cfg()
    cfg["robot"]["max_speed_deg_s"] = min(cfg["robot"]["max_speed_deg_s"], a.speed)
    io, ctrl, cam, T, truth = L.open_all(a, cfg)
    if a.sim and a.true_roll:
        io.off[4] = np.radians(a.true_roll); io.set_q(np.array(cfg["poses"]["ready"]))
    arm = ctrl.arm; edge = L.edge_of(cfg); zmin = max(grasp_tip_min(cfg), 0.015)   # straddle at mid-cube: the arm holds here while you square the cube and sags (2026-12-08: 7 -> 3 mm)
    out = HW / "runs" / ("sim" if a.sim else "") / time.strftime("roll_%Y%m%d_%H%M%S.json"); out.parent.mkdir(parents=True, exist_ok=True)
    res = dict(offset_deg_now=cfg["jointmap"]["offset_deg"][4], rounds=[], sim=a.sim, true_roll=a.true_roll)
    moved, exc = False, None

    def detect():
        det, _ = L.detect_once(cam, T, cfg, io, a.frames, None)
        if det is None or not det.ok: raise SystemExit(f"cube not found / not ok: {None if det is None else det.why}")
        return det

    def goto(q):
        if not ctrl.path_ok(q): ctrl.move_to(np.r_[np.array(cfg["poses"]["ready"])[:5], io.read()[5]])
        ctrl.move_to(q)

    try:
        if not a.sim:
            if input(f"Arm unfolds from rest to 'observe', then {a.rounds} rounds: open jaws come down AROUND the cube "
                     f"(grasp height, no closing) and go back up; {a.speed:.0f} deg/s; parks in rest at the end. "
                     "Clear? type 'go': ").strip() != "go":
                sys.exit("aborted, nothing moved")
            moved = True; rest.leave_rest(ctrl, cfg)
        L.go_observe(ctrl, cfg)
        for k in range(a.rounds):
            for _try in range(5):                                       # arm waits at 'observe' while the cube is moved
                det = detect(); r = np.hypot(det.x, det.y)
                print(f"round {k + 1}: cube x {det.x * 1000:.1f} y {det.y * 1000:.1f} (r {r * 100:.1f} cm) yaw {np.degrees(det.yaw):+.1f}")
                try:
                    p = plan_grasp(ctrl, np.array([det.x, det.y, det.z]), det.yaw, io.read(), zmin); break
                except PlanError as e:
                    print(f"   no grasp for this cube spot ({e})")
                    if a.sim or input("   Move the cube closer: ~15-20 cm in front of the base. The arm stays at 'observe'. "
                                      "Enter to look again, 'q' to stop and park: ").strip() == "q": raise
            else:
                raise PlanError("no reachable cube spot in 5 tries")
            goto(p["q_hover"]); ctrl.move_to(np.r_[p["q_pre"][:5], GRIP_CLOSED], duration=0.8)
            ctrl.move_to(p["q_pre"], duration=0.5)
            ctrl.move_to(p["q_grasp"], duration=1.5)
            qm = io.read(); jy = jaw_yaw(arm, qm); trim = dict(getattr(ctrl, "last_trim", {}))
            dq = np.degrees(qm[:5] - p["q_grasp"][:5])
            print(f"   at the cube: jaw yaw {np.degrees(jy):+.1f} (planned {np.degrees(p['yaw']):+.1f}), "
                  f"joint error {np.round(dq, 1)} deg")
            if a.sim:                                                   # the 'user': square the cube to the real jaws
                import mujoco
                m, d = io.m, io.d; R = d.site_xmat[arm.site].reshape(3, 3); ty = np.arctan2(R[1, 2], R[0, 2])
                cq = m.jnt_qposadr[m.joint("cube_free").id]; d.qpos[cq + 3:cq + 7] = [np.cos(ty / 2), 0, 0, np.sin(ty / 2)]
                d.qvel[m.jnt_dofadr[m.joint("cube_free").id]:][:6] = 0; mujoco.mj_forward(m, d)
            else:
                s = input("   Turn the cube until it sits square between the open pads (faces parallel to both pads), "
                          "keep it centred, hands off the arm. Enter when done, 's' to skip this round: ").strip()
                if s == "s": ctrl.move_to(p["q_pre"], duration=1.0); goto(p["q_hover"]); L.go_observe(ctrl, cfg); continue
            ctrl.move_to(p["q_pre"], duration=1.5)                      # straight up, jaws still open
            goto(p["q_hover"]); L.go_observe(ctrl, cfg)
            det2 = detect(); err = w90(det2.yaw - jy)
            eps = 1e-3; q1, q2 = qm[:5].copy(), qm[:5].copy(); q1[4] += eps; q2[4] -= eps
            g = (jaw_yaw(arm, q1) - jaw_yaw(arm, q2)) / (2 * eps)         # d(jaw yaw)/d(roll), ~ +-1 top-down
            d_off = float(np.degrees(err / g))
            print(f"   after squaring: cube yaw {np.degrees(det2.yaw):+.1f} -> jaw yaw error {np.degrees(err):+.1f} deg "
                  f"-> roll offset correction {d_off:+.1f} deg (moved {np.hypot(det2.x - det.x, det2.y - det.y) * 1000:.0f} mm)")
            res["rounds"].append(dict(det=det.as_dict(), det_after=det2.as_dict(), q_meas=qm.tolist(), q_plan=list(map(float, p["q_grasp"])),
                                      jaw_yaw=jy, err_deg=float(np.degrees(err)), dyaw_droll=float(g), d_offset_deg=d_off, trim=trim))
        if res["rounds"]:
            ds = np.array([r["d_offset_deg"] for r in res["rounds"]])
            res["d_offset_mean"] = float(ds.mean()); res["suggested_offset_deg"] = float(res["offset_deg_now"] + ds.mean())
            print(f"roll offset corrections {np.round(ds, 1)} -> mean {ds.mean():+.1f} deg (spread {np.ptp(ds):.1f}); "
                  f"offset_deg[4] {res['offset_deg_now']} -> {res['suggested_offset_deg']:.1f} (NOT applied)")
            if a.sim: print(f"sim: injected {a.true_roll:+.1f} deg")
        out.write_text(json.dumps(res, indent=1)); print("wrote", out)
    except rest.RestRefused:
        moved = False; raise
    except BaseException as e:
        exc = e; raise
    finally:
        try:
            if moved: rest.finish(ctrl, cfg, exc)
        finally:
            io.close(); cam.close()


if __name__ == "__main__":
    main()
