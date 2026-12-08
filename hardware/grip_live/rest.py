"""Every real run starts from the folded rest and ends back in it, slowly (user rule, 2026-12-06).

Two poses in config/cell.json (sim radians, 5 arm joints + gripper):
  poses.rest_down  the folded rest where the arm lies on itself with torque off (measured by hand with
                   tools/laptop_diag/record_rest.py). It is OUTSIDE the normal safety envelope (lift ~5 deg past
                   the model limit, tip ~1 cm above the table, links touching), so it is never a normal target.
  poses.rest       the 'park' pose just above it (tip ~5 cm up), which passes the full safety check.

leave_rest(ctrl, cfg): refuses unless the arm is in rest_down; then rest_down -> rest at rest_speed_deg_s.
park(ctrl, cfg):       current pose -> rest (normal checked path, via 'ready' if needed) -> rest_down, all at
                       rest_speed_deg_s. The caller then closes the I/O (torque off): the arm is already lying down.
finish(ctrl, cfg, exc): what scripts call in their `finally` (see the policy there).

The rest_down <-> rest step uses `corridor_check` instead of the normal check: joint-limit overshoot may only
shrink, tip and wrist may only rise, and only link contacts already present at the folded end are allowed.
"""
import sys
import numpy as np

from .core import SafetyError
from .kin import min_jerk

TOL_DEG = np.array([10.0, 8.0, 8.0, 10.0, 25.0])   # how close (per arm joint) counts as "in the rest pose"
MAX_OVERSHOOT_DEG = 10.0                           # joint-limit overshoot tolerated at the folded end
ARRIVE_TOL_DEG = 8.0                              # leave_rest must end this close to the park pose
STOP_SHORT_DEG = 2.0                              # park stops this far short of rest_down (lift, elbow, wrist_flex)


class RestError(RuntimeError):
    pass


class RestRefused(RestError):
    """Raised BEFORE any motion: scripts must not park after this (the arm never moved)."""


def _poses(cfg):
    p = cfg["poses"]
    if "rest_down" not in p:
        raise RestRefused("cell.json has no poses.rest_down: fold the arm into its rest and run "
                        "tools/laptop_diag/record_rest.py. Nothing moved.")
    return np.array(p["rest_down"], float), np.array(p["rest"], float)


def _speed(cfg):
    return min(float(cfg["robot"].get("rest_speed_deg_s", 10.0)), float(cfg["robot"]["max_speed_deg_s"]))


def at_rest(q, cfg):
    down, _ = _poses(cfg)
    return bool(np.all(np.abs(np.degrees(np.asarray(q)[:5] - down[:5])) <= TOL_DEG))


def _near_segment(q, a, b, tol_deg):
    """True if arm pose q is within tol_deg (every joint) of the straight joint segment a -> b."""
    q, a, b = (np.asarray(x, float)[:5] for x in (q, a, b)); d = b - a
    t = np.clip((q - a) @ d / max(d @ d, 1e-12), 0.0, 1.0)
    return bool(np.degrees(np.abs(q - (a + t * d))).max() <= tol_deg)


def corridor_check(ctrl, q_folded, q_park, n=40, safe_end=True):
    """Relaxed check of the straight joint path between the folded rest and the park pose (either direction).
    safe_end=False: the upper end is a pose on the way between rest and park (e.g. sagged), not checked itself.
    Raises SafetyError with the reason."""
    arm, S = ctrl.arm, ctrl.safety
    if safe_end: S.check(q_park)                                          # the park end is fully safe
    path = min_jerk(np.asarray(q_folded, float), np.asarray(q_park, float), n)
    over = lambda w: np.maximum(0.0, np.maximum(arm.lo - w[:5], w[:5] - arm.hi))
    o0 = over(path[0])
    if np.degrees(o0).max() > MAX_OVERSHOOT_DEG:
        raise SafetyError(f"folded pose {np.degrees(o0).max():.1f} deg past a joint limit (> {MAX_OVERSHOOT_DEG})")
    allowed = set(S.collisions(path[0]))
    z_tip0, z_wr0 = arm.fk(path[0][:5])[0][2], arm.fk(path[0][:5], body="wrist")[0][2]
    prev_o, prev_tip, prev_wr = o0, z_tip0, z_wr0
    for w in path[1:]:
        o = over(w)
        if np.any(o > prev_o + 1e-9): raise SafetyError("path into a joint limit")
        zt, zw = arm.fk(w[:5])[0][2], arm.fk(w[:5], body="wrist")[0][2]
        if zt < min(prev_tip, S.s["tip_z_min"]) - 0.003: raise SafetyError(f"tip goes down to z={zt:.3f}")
        if zw < min(prev_wr, S.s["wrist_z_min"]) - 0.003: raise SafetyError(f"wrist goes down to z={zw:.3f}")
        new = set(S.collisions(w)) - allowed
        if new: raise SafetyError(f"new self-contact {sorted(new)[0]}")
        prev_o, prev_tip, prev_wr = o, max(prev_tip, zt), max(prev_wr, zw)


def _move(ctrl, cfg, q6, checked=True):
    vmax, chk = ctrl.vmax, ctrl.check_safety
    ctrl.vmax = min(vmax, np.radians(_speed(cfg))); ctrl.check_safety = checked and chk
    try:
        return ctrl.move_to(np.asarray(q6, float))
    finally:
        ctrl.vmax, ctrl.check_safety = vmax, chk


def leave_rest(ctrl, cfg):
    """Folded rest -> park pose. Refuses (nothing moves) unless the arm is in its rest pose."""
    down, park = _poses(cfg); q = ctrl.q()
    off = np.degrees(np.abs(q[:5] - down[:5]))
    if np.any(off > TOL_DEG):
        names = ["pan", "lift", "elbow", "wrist_flex", "wrist_roll"]
        raise RestRefused("the arm is not in its rest pose (off by " +
                          ", ".join(f"{n} {d:.0f}" for n, d, t in zip(names, off, TOL_DEG) if d > t) +
                          " deg): fold it into the rest pose first. Nothing moved.")
    target = np.r_[park[:5], q[5]]
    try:
        corridor_check(ctrl, q, target)
    except SafetyError as e:
        raise RestRefused(f"path out of rest not safe ({e}). Nothing moved.") from e
    print(f"leaving rest -> park pose at {_speed(cfg):.0f} deg/s", flush=True)
    q = _move(ctrl, cfg, target, checked=False)
    err = np.degrees(np.abs(q[:5] - target[:5]))
    print("  reached park pose, error per joint (deg):", err.round(1).tolist(), flush=True)
    if err.max() > ARRIVE_TOL_DEG:
        raise SafetyError(f"did not reach the park pose (error {err.round(1).tolist()} deg, limit {ARRIVE_TOL_DEG}); "
                          f"measured {np.degrees(q).round(1).tolist()} deg")
    return q


def park(ctrl, cfg):
    """Current pose -> park pose (checked, via 'ready' if the straight path is unsafe) -> folded rest."""
    down, park_q = _poses(cfg); q = ctrl.q()
    if at_rest(q, cfg): return q
    target = np.r_[park_q[:5], q[5]]
    print(f"parking: back to rest at {_speed(cfg):.0f} deg/s", flush=True)
    on_way = _near_segment(q, down, park_q, ARRIVE_TOL_DEG)       # between rest and park (e.g. sagged at park)
    if not on_way:
        if not ctrl.path_ok(target):
            hub = np.r_[np.array(cfg["poses"]["ready"])[:5], q[5]]
            if not (ctrl.path_ok(hub) and ctrl.path_ok(target, q0=hub)):
                raise RestError("no safe path back to the park pose; support the arm and fold it by hand "
                                f"({ctrl.path_why(target)})")
            _move(ctrl, cfg, hub)
        _move(ctrl, cfg, target)
    q = ctrl.q(); folded = down[:5].copy()
    # stop 2 deg short on lift / elbow / wrist_flex: the servos never press the arm into itself; the last
    # 2 deg settle when torque goes off
    folded[1:4] += np.radians(STOP_SHORT_DEG) * np.sign(park_q[1:4] - down[1:4])
    folded = np.r_[folded, q[5]]
    corridor_check(ctrl, folded, q, safe_end=not on_way)
    _move(ctrl, cfg, folded, checked=False)
    ctrl.io.sleep(0.5)
    return ctrl.q()


def finish(ctrl, cfg, exc=None, ask=True):
    """End-of-run policy (call in `finally`, before closing the I/O):
      - normal end or Ctrl-C        -> park slowly, then the caller turns torque off.
      - any other error (tracking error, unsafe path, voltage, ...) -> hold position and ASK whether to park
        (y) or to turn torque off where it is (anything else). Never moves on its own after a fault."""
    if ctrl is None: return
    fault = exc is not None and not isinstance(exc, KeyboardInterrupt)
    if fault:
        ctrl.hold()
        if isinstance(exc, ConnectionError) or "status packet" in str(exc).lower():
            # 2026-12-07: all servos stopped answering mid-move and came back rebooted (goal == present, torque off):
            # they are LIMP, nothing can hold or park them, and a park "succeeds" without moving anything.
            print(f"\n!! stopped by: {exc!r}\n   LOST CONTACT with the servos: they may have rebooted and be LIMP."
                  "\n   Support the arm now. Not parking. Fold it into rest by hand, check power/cables, then rerun.",
                  flush=True)
            return
        print(f"\n!! stopped by: {exc!r}\n   the arm is HOLDING its position.", flush=True)
        if not ask or not sys.stdin or not sys.stdin.isatty():
            print("   (no prompt available: not parking; torque goes off now - support the arm)"); return
        try:
            r = input("   Park it slowly back to rest? [y = park / Enter = torque off here, support the arm]: ")
        except (EOFError, KeyboardInterrupt):
            r = ""
        if r.strip().lower() != "y": return
    try:
        park(ctrl, cfg)
        print("arm parked in its rest pose", flush=True)
    except BaseException as e:
        ctrl.hold()
        print(f"!! could not park ({e!r}); support the arm before torque goes off", flush=True)
        if ask and sys.stdin and sys.stdin.isatty():
            try: input("   Support the arm, then press Enter to turn torque off: ")
            except (EOFError, KeyboardInterrupt): pass
