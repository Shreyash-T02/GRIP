"""Step 2 on hardware: joint-zero + D415 extrinsic calibration with an ArUco marker on the gripper.

Prerequisites:
  - `lerobot-calibrate --robot.type=so101_follower ...` done (official LeRobot SO-101 procedure)
  - `python joint_check.py` passed (config/cell.json jointmap.verified = true)
  - D415 clamped in place, serial in config/cell.json; marker (config/aruco_marker_print.pdf, 100 %) glued flat
    on the right-hand side face of the gripper housing (picture: config/marker_placement.png); its black-square size in marker.size_m

Commands (add --sim to any of them to run against the MuJoCo twin instead of hardware):
  python calibrate.py plan               # sim: choose 60 safe poses where the marker faces the D415 -> config/calib_poses.json
  python calibrate.py collect            # robot visits the poses; saves runs/calib_<time>/ (images, data, camera info)
  python calibrate.py solve  [RUN_DIR]   # fit 15 parameters, cross-validate, quality gates -> RUN_DIR/calib_result.json
  python calibrate.py verify [RUN_DIR]   # live overlay of the model on the D415 image + table-plane check
  python calibrate.py apply  [RUN_DIR]   # write config/calib_d415.json and refined joint offsets into cell.json
RUN_DIR defaults to the newest runs/calib_* directory.
"""
import argparse, json, shutil, sys, time
from pathlib import Path
import numpy as np
import cv2

HW = Path(__file__).resolve().parent
sys.path.insert(0, str(HW))
from grip_live.core import load_cfg, save_cfg, Controller, CFG  # noqa: E402
from grip_live import calib, rest  # noqa: E402

POSES = HW / "config" / "calib_poses.json"
RESULT = HW / "config" / "calib_d415.json"
GATES = dict(min_poses=15, rms_px=1.5, cv_median_px=1.5, max_offset_deg=10.0, marker_size_rel=0.03)
SIM_TRUE_OFFSET_DEG = (0.0, 3.0, -2.5, 4.0, 0.0)          # injected encoder-zero errors for --sim


def nominal_cam(cfg):
    c = cfg["cameras"]["d415"]
    return tuple(c.get("nominal_pos", (0.30, -0.42, 0.32))), tuple(c.get("nominal_target", (0.18, 0.0, 0.06)))


def run_root(sim):
    return HW / "runs" / "sim" if sim else HW / "runs"           # sim runs never mix with (committed) real runs


def latest_run(sim=False):
    runs = sorted(run_root(sim).glob("calib_*"))
    if not runs: sys.exit("no runs/calib_* directory; run `collect` first")
    return runs[-1]


def open_hw(cfg, sim, need_arm=True, start=None):
    """-> (io, ctrl, cam). Sim: twin with injected joint-zero errors and the twin's D415 (arm placed at `start`)."""
    if sim:
        from sim_harness import make_sim_raw_io
        io, cam = make_sim_raw_io(cfg, true_offset_deg=SIM_TRUE_OFFSET_DEG, start=start)
        return io, Controller(io, cfg), cam
    from grip_live.io_real import RealIO, RSCamera
    c = cfg["cameras"]["d415"]
    if not c["serial"]: sys.exit("set cameras.d415.serial in config/cell.json (lerobot-find-cameras realsense)")
    cam = RSCamera(c["serial"], c["width"], c["height"], c["fps"], depth=True)
    io = RealIO(cfg) if need_arm else None
    return io, (Controller(io, cfg) if io else None), cam


# ------------------------------------------------------------------------------------------------ plan
def cmd_plan(a, cfg):
    from grip_live.io_sim import build_with_marker, SimIO, SimCamera
    pos, tgt = nominal_cam(cfg)
    m, d = build_with_marker(cfg, scene_cam_pos=pos, scene_cam_target=tgt)
    io = SimIO(m, d); cam = SimCamera(m, d, "d415"); ctrl = Controller(io, cfg); det = calib.detector(cfg["marker"])
    import mujoco
    from grip_live.kin import Arm, load_model
    gm, gd = load_model(); garm = Arm(gm, gd)
    dofs = [gm.jnt_dofadr[gm.joint(n).id] for n in ("shoulder_lift", "elbow_flex")]

    def load_ok(q6):
        """Real-arm limits learned on the new arm (2026-12-06): the shoulder sags > 8 deg (LeRobot's 8 deg clamp
        x P=16 caps its effort) when stretched out low, and the gripper then reaches the table."""
        tip = garm.fk(q6[:5])[0]
        if tip[2] < a.z_min or np.hypot(tip[0], tip[1]) > a.r_max: return False
        gd.qpos[:] = 0; gd.qpos[garm.qadr] = q6[:5]; gd.qvel[:] = 0; mujoco.mj_forward(gm, gd)
        tau = np.abs(gd.qfrc_bias[dofs])
        return tau[0] <= a.lift_tau_max and tau[1] <= a.elbow_tau_max

    Tcb_over = np.array(json.loads(Path(a.cam_pose).read_text())["T_cam_base"]) if a.cam_pose else None
    if a.cam_pose and not a.cam_model: raise SystemExit("--cam-pose needs --cam-model RUN (marker placement + joint corrections)")
    applied = bool(a.cam_model) and cfg["jointmap"].get("calibrated_from") == Path(a.cam_model).name
    real = calib.RealModel(garm, a.cam_model, Tcb_over, applied=applied) if a.cam_model else None
    if real is not None and a.cam_pose: real.run += f" + camera from {Path(a.cam_pose).name}"
    if applied: real.run += " (its joint corrections already applied)"

    def visible(q6):
        if not load_ok(q6): return False
        if real is not None:   # measured camera + marker + joint corrections from a solved real run
            c, side, margin, ang = real.predict(q6)
            return c is not None and side > a.side_min and margin > a.margin and ang <= a.max_view_angle
        io.set_q(q6); c = calib.detect(det, cam.read()[0], cfg["marker"]["id"])
        if c is None: return False
        side = np.linalg.norm(c[0] - c[1]); margin = min(c[:, 0].min(), c[:, 1].min(), cam.w - c[:, 0].max(), cam.h - c[:, 1].max())
        return side > a.side_min and margin > a.margin   # big enough and away from the image border (real camera pose differs)
    print(f"plan limits: tip z >= {a.z_min * 100:.0f} cm, reach <= {a.r_max * 100:.0f} cm, gravity load lift <= {a.lift_tau_max} "
          f"/ elbow <= {a.elbow_tau_max} N m, marker >= {a.side_min} px, >= {a.margin} px from the image edge")
    print(f"visibility: {'REAL camera model from ' + real.run + f' (view angle <= {a.max_view_angle} deg)' if real else 'sim render, nominal camera'}")
    t0 = time.time()
    poses, ncand = calib.plan_poses(ctrl.arm, ctrl.safety, visible, n=a.n, n_cand=a.n_cand, seed=a.seed)
    limits = dict(z_min=a.z_min, r_max=a.r_max, lift_tau_max=a.lift_tau_max, elbow_tau_max=a.elbow_tau_max,
                  side_min=a.side_min, margin=a.margin, cam_model=real.run if real else None,
                  max_view_angle=a.max_view_angle if real else None)
    POSES.write_text(json.dumps(dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), nominal_cam_pos=pos, nominal_cam_target=tgt,
                                     marker=cfg["marker"], n_candidates_visible=ncand, plan_limits=limits,
                                     poses_sim_rad=poses.round(5).tolist()), indent=1))
    print(f"{len(poses)} poses from {ncand} visible candidates ({time.time() - t0:.0f}s) -> {POSES}")


# ------------------------------------------------------------------------------------------------ collect
def cmd_collect(a, cfg):
    if not POSES.exists(): sys.exit("run `calibrate.py plan` first")
    if not cfg["jointmap"].get("verified") and not a.sim: sys.exit("run joint_check.py first (jointmap not verified)")
    P = json.loads(POSES.read_text()); poses = np.array(P["poses_sim_rad"])
    if P["marker"] != cfg["marker"]: sys.exit("marker settings changed since `plan`; re-run plan")
    out = run_root(a.sim) / time.strftime("calib_%Y%m%d_%H%M%S"); out.mkdir(parents=True)
    start = np.array(cfg["poses"]["rest_down"]) if a.sim and "rest_down" in cfg["poses"] else None
    io, ctrl, cam = open_hw(cfg, a.sim, start=start)
    cfg_run = json.loads(json.dumps(cfg)); cfg_run["robot"]["max_speed_deg_s"] = min(cfg["robot"]["max_speed_deg_s"], a.speed)
    ctrl.cfg = cfg_run; ctrl.vmax = np.radians(cfg_run["robot"]["max_speed_deg_s"])
    moved, exc = False, None
    try:
        if not a.sim:
            print(f"The arm starts FOLDED IN ITS REST POSE, unfolds slowly, visits {len(poses)} poses at <= {a.speed:.0f} deg/s "
                  f"(about {len(poses) * 8 // 60 + 1} min) and parks back in rest.")
            print("Workspace clear? Hand near the power switch? D415 clamped? Marker glued flat?")
            if input("Type 'go' to start: ").strip() != "go": sys.exit("aborted, nothing moved")
        if not a.sim or start is not None:
            moved = True; rest.leave_rest(ctrl, cfg_run)
        data = calib.collect(ctrl, cam, calib.detector(cfg["marker"]), cfg["marker"], poses, out,
                             hub=np.array(cfg["poses"]["ready"]))
        rgb, dep = cam.read()
        np.save(out / "depth_last.npy", dep.astype(np.float32)); cv2.imwrite(str(out / "rgb_last.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        info = cam.info() if hasattr(cam, "info") else dict(K=cam.K.tolist(), dist=cam.dist.tolist())
        json.dump(dict(sim=a.sim, camera=info, cell=cfg, n_detected=int(data["ok"].sum()), n_poses=len(poses)),
                  open(out / "collect_info.json", "w"), indent=1)
        print(f"detected marker in {int(data['ok'].sum())}/{len(poses)} poses -> {out}")
        if data["ok"].sum() < GATES["min_poses"]:
            print("!! too few detections: is the marker on the D415-facing side? is the camera where plan assumed?")
    except rest.RestRefused:
        moved = False; raise                                          # refused before any motion: do not park
    except BaseException as e:
        exc = e; raise
    finally:
        try:
            if moved: rest.finish(ctrl, cfg_run, exc, ask=not a.sim)
        finally:
            io.close(); cam.close()


# ------------------------------------------------------------------------------------------------ solve
def cmd_solve(a, cfg):
    run = Path(a.run) if a.run else latest_run(a.sim)
    data = dict(np.load(run / "calib_data.npz"))
    # Detections whose corners touch the image border are biased (corner refinement clipped; collect 3 on 2026-12-06:
    # the 3 worst poses, 4 px each, all had corners 4-5 px from the edge). Drop them.
    c = data["corners"]; W, H = cfg["cameras"]["d415"]["width"], cfg["cameras"]["d415"]["height"]
    edge = np.minimum.reduce([c[:, :, 0].min(1), c[:, :, 1].min(1), W - c[:, :, 0].max(1), H - c[:, :, 1].max(1)])
    near = data["ok"] & (edge < a.edge_min)
    if near.any():
        print(f"dropping {int(near.sum())} detections < {a.edge_min:.0f} px from the image edge: poses {np.where(near)[0].tolist()}")
        data["ok"] = data["ok"] & ~near
    from grip_live.kin import Arm, load_model
    arm = Arm(*load_model())
    out, per_pose = calib.solve(arm, data, fit_size=True, fix_joints=a.fix_joints)
    out["run"] = run.name
    size_cfg = float(data["size"]); size_fit = out["marker_size_fit_m"]
    checks = {
        f"poses >= {GATES['min_poses']}": out["n_poses"] >= GATES["min_poses"],
        f"rms <= {GATES['rms_px']} px": out["rms_px"] <= GATES["rms_px"],
        f"held-out median <= {GATES['cv_median_px']} px": out["cv_median_px"] <= GATES["cv_median_px"],
        f"|joint offsets| <= {GATES['max_offset_deg']} deg": max(abs(v) for v in out["joint_offset_deg"].values()) <= GATES["max_offset_deg"],
        f"marker size within {GATES['marker_size_rel']:.0%} of config": abs(size_fit / size_cfg - 1) <= GATES["marker_size_rel"],
    }
    out["gates"] = checks; out["passed"] = all(checks.values())
    json.dump(out, open(run / "calib_result.json", "w"), indent=1)
    np.save(run / "per_pose_px.npy", per_pose)
    print(f"\nrun {run.name}: {out['n_poses']} poses used ({out['n_missing']} missing)")
    print(f"reprojection rms {out['rms_px']:.2f} px | held-out median {out['cv_median_px']:.2f} px (~{out['cv_median_mm']:.2f} mm), p95 {out['cv_p95_px']:.2f} px")
    print("joint zero corrections (deg):", {k: round(v, 2) for k, v in out["joint_offset_deg"].items()}, "+/-", np.round(out["joint_offset_sd_deg"], 2).tolist())
    print(f"marker size: config {size_cfg * 1000:.1f} mm, fitted {size_fit * 1000:.1f} mm")
    print("D415 position in robot base frame (m):", np.round(out["cam_pos_in_base"], 3).tolist())
    for k, v in checks.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    if not out["passed"]:
        print("\nHints: huge residuals -> a joint sign is wrong (redo joint_check) or the marker moved; "
              "size mismatch -> measure the printed marker; few poses -> camera far from the planned spot (re-plan with nominal_pos).")
    worst = np.argsort(per_pose)[::-1][:3]; print("worst poses (px):", {int(i): round(float(per_pose[i]), 2) for i in worst})
    if a.sim:
        print("SIM truth offsets (deg):", dict(zip(["shoulder_lift", "elbow_flex", "wrist_flex"], SIM_TRUE_OFFSET_DEG[1:4])))
    return out


# ------------------------------------------------------------------------------------------------ verify
def project_model(arm, T_cb, K, dist, q6, dq):
    q5 = np.asarray(q6[:5]) + dq; P = []
    for b in ["shoulder", "upper_arm", "lower_arm", "wrist", "gripper"]: P.append(arm.fk(q5, body=b)[0])
    P.append(arm.fk(q5)[0]); P = np.array(P)
    uv, _ = cv2.projectPoints(P, cv2.Rodrigues(T_cb[:3, :3])[0], T_cb[:3, 3], K, dist); return uv.reshape(-1, 2)


def cmd_verify(a, cfg):
    run = Path(a.run) if a.run else latest_run(a.sim); res = json.load(open(run / "calib_result.json"))
    T_cb = np.array(res["T_cam_base"]); dq = np.zeros(5)
    for j, n in zip(calib.EST_J, ["shoulder_lift", "elbow_flex", "wrist_flex"]): dq[j] = np.radians(res["joint_offset_deg"][n])
    from grip_live.kin import Arm, load_model
    arm = Arm(*load_model())
    io, ctrl, cam = open_hw(cfg, a.sim)
    try:
        if a.sim: ctrl.move_to(np.array([0.3, -0.4, 0.9, 0.9, 0.2, 0.6]))
        rgb, dep = cam.read(); q6 = io.read()
        uv = project_model(arm, T_cb, cam.K, cam.dist, q6, dq)
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for i in range(len(uv) - 1): cv2.line(img, tuple(map(int, uv[i])), tuple(map(int, uv[i + 1])), (0, 255, 255), 2)
        for p in uv: cv2.circle(img, tuple(map(int, p)), 5, (0, 0, 255), -1)
        cv2.putText(img, "yellow/red = model joints from calibration; should sit on the real arm", (8, 20), 0, 0.5, (0, 255, 255), 1)
        n, off, ninl = calib.table_plane(dep, cam.K, T_cb)
        tilt = float(np.degrees(np.arccos(abs(n[2]))))
        ok = abs(off) < 0.004 and tilt < 1.0
        rep = dict(run=run.name, table_normal=n.tolist(), table_offset_mm=off * 1000, table_tilt_deg=tilt, inliers=ninl,
                   pass_table=ok, joints_deg=np.degrees(q6).round(2).tolist())
        cv2.imwrite(str(run / "verify_overlay.jpg"), img); json.dump(rep, open(run / "verify.json", "w"), indent=1)
        print(f"table plane: offset {off * 1000:+.1f} mm, tilt {tilt:.2f} deg, {ninl} inlier points -> {'PASS' if ok else 'CHECK'}")
        print(f"overlay: {run / 'verify_overlay.jpg'}  (the model skeleton must lie on the arm)")
        print("(table offset ~0 means the base sits on the table and the camera pose is right; a few mm can be a base spacer.)")
    finally:
        io.close(); cam.close()


# ------------------------------------------------------------------------------------------------ apply
def cmd_apply(a, cfg):
    run = Path(a.run) if a.run else latest_run(a.sim); res = json.load(open(run / "calib_result.json"))
    if not res["passed"] and not a.force: sys.exit("calibration did not pass its gates; fix or use --force")
    info = json.load(open(run / "collect_info.json"))
    if info["sim"] != a.sim: sys.exit("run was collected in a different mode (sim vs real)")
    new = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), run=run.name, T_cam_base=res["T_cam_base"],
               T_base_cam=np.linalg.inv(np.array(res["T_cam_base"])).tolist(), camera=info["camera"],
               rms_px=res["rms_px"], cv_median_mm=res["cv_median_mm"], marker_size_fit_m=res["marker_size_fit_m"])
    jm = cfg["jointmap"]; off = list(jm["offset_deg"])
    for j, n in zip(calib.EST_J, ["shoulder_lift", "elbow_flex", "wrist_flex"]): off[j] = round(off[j] + res["joint_offset_deg"][n], 3)
    if a.sim:
        json.dump(new, open(run / "calib_d415.sim.json", "w"), indent=1)
        print("sim: would set offset_deg =", off, "; wrote", run / "calib_d415.sim.json"); return
    shutil.copy(CFG, run / "cell.before_apply.json")
    if RESULT.exists(): shutil.copy(RESULT, run / "calib_d415.before_apply.json")
    jm["offset_deg"] = off; jm["calibrated_from"] = run.name; save_cfg(cfg)
    RESULT.write_text(json.dumps(new, indent=1))
    print("joint offsets now", off, "\nwrote", RESULT, "\nRe-run `calibrate.py collect` + `solve` once more: corrections should now be ~0.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "collect", "solve", "verify", "apply"])
    ap.add_argument("run", nargs="?"); ap.add_argument("--sim", action="store_true")
    ap.add_argument("--n", type=int, default=60); ap.add_argument("--n-cand", type=int, default=3000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=20.0, help="max joint speed during collect [deg/s]")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fix-joints", action="store_true", help="solve: camera + marker only, keep the configured joint zeros")
    g = ap.add_argument_group("plan limits (defaults from the new arm, 2026-12-06)")
    g.add_argument("--z-min", type=float, default=0.08, help="min fingertip height [m]")
    g.add_argument("--r-max", type=float, default=0.25, help="max fingertip reach from the base axis [m]")
    g.add_argument("--lift-tau-max", type=float, default=0.40, help="max gravity load on shoulder_lift [N m]")
    g.add_argument("--elbow-tau-max", type=float, default=0.46, help="max gravity load on elbow_flex [N m]")
    g.add_argument("--side-min", type=float, default=26.0, help="min marker side in the planned image [px]")
    g.add_argument("--margin", type=float, default=50.0, help="min marker distance from the image edge [px]")
    g.add_argument("--cam-model", default=None, help="solved REAL run dir: plan visibility with its measured camera/marker/"
                                                     "joint corrections instead of the sim render")
    ap.add_argument("--edge-min", type=float, default=10.0, help="solve: drop detections closer than this to the image edge [px]")
    g.add_argument("--cam-pose", default=None, help="with --cam-model: JSON with T_cam_base overriding the run's camera "
                                                    "(tools/laptop_diag/tilt_cam.json after re-aiming the D415)")
    g.add_argument("--max-view-angle", type=float, default=60.0, help="with --cam-model: max marker tilt from the view ray [deg]")
    a = ap.parse_args(); cfg = load_cfg()
    dict(plan=cmd_plan, collect=cmd_collect, solve=cmd_solve, verify=cmd_verify, apply=cmd_apply)[a.cmd](a, cfg)


if __name__ == "__main__":
    main()
