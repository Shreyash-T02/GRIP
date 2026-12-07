"""Step 5 on hardware: scripted grasp trials with logged perturbations and automatic labels (grip_live/grasp.py).

Prerequisites: joint_check, calibrate (apply), localize.py checked with a ruler, cube.edge_m set.

  python grasp_executor.py --n 5 --no-pert --speed 15     # first real run: nominal grasps, slow
  python grasp_executor.py --n 50                         # a session with perturbations (twin ranges)
  python grasp_executor.py --sim --n 40 [--no-pert]       # twin: same code, label checked against ground truth

Each session writes runs/grasp_<time>/ (sim: runs/sim/...):
  trials.jsonl   one record per trial: detection, perturbation, plan, phase timestamps, 30 Hz joint log
                 (time, measured q, commanded q), labels (vision / stall / agree)
  session.json   settings + summary
  live.json, live_<cam>.jpg   current state + newest image, for watching (grip_live/live.py; sync_runs.py streams them)
Real runs start with the arm folded in its rest pose and end parked back in it (grip_live/rest.py).
Ctrl-C: the arm parks slowly. A safety stop (tracking error, voltage, ...): the arm holds and you choose park / torque off.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HW = Path(__file__).resolve().parent
sys.path.insert(0, str(HW)); sys.path.insert(0, str(HW / "sim"))
from grip_live.core import load_cfg, Controller, SafetyError  # noqa: E402
from grip_live.grasp import Trials, PlanError, NeedReset  # noqa: E402
from grip_live.record import Recorder  # noqa: E402
from grip_live.live import LiveStatus  # noqa: E402
from grip_live import rest  # noqa: E402
import twin  # noqa: E402  (perturbation / placement samplers; pure numpy)

CALIB = HW / "config" / "calib_d415.json"


def stop_rec(tr):
    """Close a half-written recording (its trial is not in trials.jsonl, so it is ignored downstream)."""
    if tr.recorder is not None and tr.recorder.active: tr.recorder.stop()


def sample_place(rng):
    """Where a held cube is put down: the comfortable middle of the reach (r 16-24 cm, +-30 deg), random yaw."""
    r, th = rng.uniform(0.16, 0.24), rng.uniform(-0.5, 0.5)
    return (r * np.cos(th), r * np.sin(th)), float(rng.uniform(-np.pi / 4, np.pi / 4))


def no_pert(rng):
    return dict(dx=0.0, dy=0.0, dz=0.0, dyaw=0.0)


def jsonable(o):
    if isinstance(o, dict): return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray): return o.round(5).tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)): return o.item()
    return o


def open_all(a, cfg):
    if a.sim:
        import mujoco
        from grip_live.io_sim import SimIO, SimCamera
        rng = np.random.default_rng(a.seed + 1000); (cx, cy), cyaw = twin.sample_cube(rng)
        m, d = twin.build(cube_xy=(cx, cy)); cq = m.jnt_qposadr[m.joint("cube_free").id]
        d.qpos[cq + 3:cq + 7] = [np.cos(cyaw / 2), 0, 0, np.sin(cyaw / 2)]
        io = SimIO(m, d); io.set_q(np.array(cfg["poses"]["observe"])); mujoco.mj_forward(m, d)
        cam = SimCamera(m, d, "d415"); io.cube_z = lambda: float(d.qpos[cq + 2])
        rec_cams = {"d415": cam}
        if a.sim_wrist: rec_cams["d435"] = SimCamera(m, d, "d435")

        def human_reset(rng):          # sim stand-in for "put the cube back": teleport it to a random spot
            (x, y), yaw = twin.sample_cube(rng); d.qpos[cq:cq + 3] = [x, y, twin.CUBE / 2]
            d.qpos[cq + 3:cq + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]; d.qvel[:] = 0; mujoco.mj_forward(m, d)
        io.human_reset = human_reset
        return io, cam, cam.true_T_cam_base(), rec_cams
    if not CALIB.exists(): sys.exit("no config/calib_d415.json: run calibrate.py first")
    c = cfg["cameras"]["d415"]
    from grip_live.io_real import RealIO, RSCamera
    cam = RSCamera(c["serial"], c["width"], c["height"], c["fps"], depth=True)
    rec_cams = {"d415": cam}
    w = cfg["cameras"].get("d435", {})
    if w.get("serial"):                    # wrist camera: recorded only (not used for localization / labels)
        rec_cams["d435"] = RSCamera(w["serial"], w["width"], w["height"], w["fps"], depth=bool(w.get("depth", False)))
    return RealIO(cfg), cam, np.array(json.loads(CALIB.read_text())["T_cam_base"]), rec_cams


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true"); ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--no-pert", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=None, help="max joint speed [deg/s] (default: cell.json)")
    ap.add_argument("--no-record", action="store_true", help="do not save camera streams")
    ap.add_argument("--sim-wrist", action="store_true", help="sim: also record the twin's wrist camera")
    ap.add_argument("--no-live", action="store_true", help="do not write live.json / live_*.jpg (grip_live/live.py)")
    a = ap.parse_args(); cfg = load_cfg()
    if not a.sim and not cfg["jointmap"].get("verified"): sys.exit("run joint_check.py first")
    if a.speed: cfg["robot"]["max_speed_deg_s"] = min(cfg["robot"]["max_speed_deg_s"], a.speed)
    edge = float(cfg.get("cube", {}).get("edge_m", 0.03))
    io, cam, T, rec_cams = open_all(a, cfg); ctrl = Controller(io, cfg)
    out = (HW / "runs" / ("sim" if a.sim else "")) / time.strftime("grasp_%Y%m%d_%H%M%S"); out.mkdir(parents=True)
    truth = {}
    live = None if a.no_live else LiveStatus(out, info=dict(sim=a.sim, n=a.n, no_pert=a.no_pert, speed=cfg["robot"]["max_speed_deg_s"]),
                                             peek_cams=None if a.sim else rec_cams)

    def on_phase(name, rec):
        if live is not None: live.set(state="trial", phase=name, trial=rec["idx"])
        if a.sim and name == "label": truth[rec["idx"]] = io.cube_z() - edge / 2 > 0.02   # sim ground truth: cube lifted

    def wait(msg, prompt):             # a prompt for the person at the robot; shown in live.json while waiting
        if live is not None: live.set(state="waiting", phase=None, message=msg)
        r = input(prompt)
        if live is not None: live.set(state="running", message="")
        return r

    tr = Trials(io, ctrl, cam, T, cfg, np.random.default_rng(a.seed), no_pert if a.no_pert else twin.sample_pert,
                sample_place, edge=edge, on_phase=on_phase,
                recorder=None if a.no_record else Recorder(rec_cams, fps=cfg["robot"]["fps"]), rec_dir=out / "trials")
    if tr.recorder is not None: tr.recorder.live = live
    sess = dict(sim=a.sim, n=a.n, no_pert=a.no_pert, seed=a.seed, speed=cfg["robot"]["max_speed_deg_s"], edge=edge,
                started=time.strftime("%Y-%m-%d %H:%M:%S"), cfg=cfg, T_cam_base=T,
                cameras={k: (c.info() if hasattr(c, "info") else {}) for k, c in rec_cams.items()}, recorded=not a.no_record)
    recs = []; n_reset = 0; rng_reset = np.random.default_rng(a.seed + 7)
    moved, exc = False, None
    try:
        if not a.sim:
            print(f"{a.n} grasp trials at <= {cfg['robot']['max_speed_deg_s']:.0f} deg/s, {'NO' if a.no_pert else 'with'} perturbations.")
            print("The arm starts FOLDED IN ITS REST POSE and parks back in it at the end.")
            print("Workspace clear except the cube? Hand near the power switch?")
            if wait("waiting for 'go' at the laptop", "Type 'go' to start: ").strip() != "go": sys.exit("aborted, nothing moved")
            moved = True; rest.leave_rest(ctrl, cfg)
        if live is not None: live.set(state="running")
        i = 0
        while i < a.n:
            try:
                rec = tr.run(i)
            except PlanError as e:
                stop_rec(tr); print(f"[{i}] no safe grasp for this cube pose ({e}); cube must be moved"); tr.det = None; n_reset += 1
                if a.sim: io.human_reset(rng_reset); continue
                if live is not None: live.set(resets=n_reset)
                wait(f"no safe grasp ({e}): move the cube", "Move the cube to a new spot in front of the robot and press Enter..."); continue
            except NeedReset as e:
                stop_rec(tr); print(f"[{i}] {e}"); tr.det = None; n_reset += 1
                if a.sim: io.human_reset(rng_reset); continue
                if live is not None: live.set(resets=n_reset)
                wait(f"{e}: put the cube back", "Put the cube back in the workspace (10-30 cm in front of the robot) and press Enter..."); continue
            except BaseException:
                stop_rec(tr); raise
            if a.sim: rec["label"]["truth_held"] = bool(truth.get(i))
            recs.append(rec)
            with open(out / "trials.jsonl", "a") as f: f.write(json.dumps(jsonable(rec)) + "\n")
            if live is not None: live.event("trial_done", idx=i)          # sync_runs.py sends this trial now
            L = rec["label"]; p = rec["pert"]
            line = (f"[{i}] pert dx {p['dx'] * 1000:+.0f} dy {p['dy'] * 1000:+.0f} dz {p['dz'] * 1000:+.0f} mm dyaw {np.degrees(p['dyaw']):+.0f}"
                  f"  -> vision {L['vision_held']} (obj px {L['n_obj']})  stall {L['stall_held']} (grip {L['grip_hold']:+.2f})"
                  + (f"  truth {L['truth_held']}" if a.sim else "") + f"  {rec['t1'] - rec['t0']:.0f} s")
            print(line)
            if live is not None:
                live.set(state="running", phase=None, trials_done=len(recs), last_trial=line, resets=n_reset,
                         held_vision=sum(bool(r["label"]["vision_held"]) for r in recs), last_rec_ms_p99=rec.get("recording", {}).get("tick_ms_p99"))
            i += 1
    except rest.RestRefused:
        moved = False; raise                                          # refused before any motion: do not park
    except (KeyboardInterrupt, SafetyError) as e:
        import traceback; traceback.print_exc(limit=4); print("stopped:", repr(e)); ctrl.hold(); exc = e
        if live is not None: live.set(state="stopped", message=repr(e)[:300])
    except BaseException as e:
        exc = e; raise
    finally:
        try:
            if moved: rest.finish(ctrl, cfg, exc)
        except BaseException as e:
            print("could not park the arm:", repr(e))
        L = [r["label"] for r in recs]
        summ = dict(trials=len(recs), human_resets=n_reset, held_vision=sum(bool(l["vision_held"]) for l in L),
                    agree=sum(l["agree"] for l in L), vision_none=sum(l["vision_held"] is None for l in L))
        if a.sim:
            summ["vision_eq_truth"] = sum(l["vision_held"] == l["truth_held"] for l in L)
            summ["stall_eq_truth"] = sum(l["stall_held"] == l["truth_held"] for l in L)
            summ["held_truth"] = sum(l["truth_held"] for l in L)
        sess["summary"] = summ; sess["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
        json.dump(jsonable(sess), open(out / "session.json", "w"), indent=1)
        print("summary:", summ, "\nwrote", out)
        if live is not None: live.event("session_end", trials=len(recs))
        if live is not None: live.set(summary=summ); live.close("stopped" if live.s["state"] == "stopped" else "ended")
        io.close()
        for c in {id(c): c for c in [cam, *rec_cams.values()]}.values(): c.close()


if __name__ == "__main__":
    main()
