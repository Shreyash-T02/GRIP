"""Watch the Addendum 3 ACT policy run live in the MuJoCo twin (needs a display, e.g. VNC).

  DISPLAY=:4 MUJOCO_GL=glfw hardware/.venv-lr/bin/python -I hardware/sim/watch_policy.py [--ckpt 20000] [--speed 1.0]

Runs the policy closed loop in real time on the registered rollout starts (seed 2), episode after episode.
Insets: wrist camera (bottom left) and scene camera (bottom right), the images the policy and GRIP see.
Top-left text: episode, time, gripper state, and the physics label of each close once it is known.
Keys: Space pause/resume, Right skip to next episode. Mouse: orbit / pan / zoom. Close the window to quit.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import cv2, torch, mujoco, mujoco.viewer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import policy_sim as P, twin  # noqa: E402
from grip_live.kin import Arm, GRIP_OPEN  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", type=int, default=20000); ap.add_argument("--tag", default="act100")
ap.add_argument("--speed", type=float, default=1.0); ap.add_argument("--start", type=int, default=0)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
pdir = P.DATA / "policies" / a.tag; st = dict(np.load(pdir / "stats.npz"))
stats = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in st.items()}
pol = P.make_policy(stats, dev); pol.load_state_dict(torch.load(pdir / f"ckpt_{a.ckpt}.pt", map_location=dev)); pol.eval()
m, d = twin.build(); arm = Arm(m, d); r = twin.Renderer(m, d, 320, 240)
cq = m.jnt_qposadr[m.joint("cube_free").id]; gq = m.jnt_qposadr[m.joint("gripper").id]; sub = int(round(1 / (30 * m.opt.timestep)))
rng = np.random.default_rng(2); starts = [twin.sample_cube(rng) for _ in range(150)]
state = dict(pause=False, skip=False)


def on_key(k):
    if k == 32: state["pause"] = not state["pause"]
    elif k == 262: state["skip"] = True


with mujoco.viewer.launch_passive(m, d, key_callback=on_key, show_left_ui=False, show_right_ui=False) as v:
    v.cam.lookat[:] = [0.18, 0.0, 0.05]; v.cam.distance = 0.75; v.cam.azimuth = 150; v.cam.elevation = -25
    held_n = tried_n = 0; ep = a.start
    while v.is_running():
        xy, yaw = starts[ep % 150]; mujoco.mj_resetData(m, d)
        d.qpos[cq:cq + 3] = [xy[0], xy[1], twin.CUBE / 2]; d.qpos[cq + 3:cq + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qpos[arm.qadr] = P.Q_HOME; d.qpos[gq] = GRIP_OPEN; arm.set_ctrl(P.Q_HOME, GRIP_OPEN); mujoco.mj_forward(m, d)
        pol.reset(); cmds, cz, msgs = [], [], []; state["skip"] = False
        for t in range(P.T_EP):
            while state["pause"] and v.is_running(): time.sleep(0.05)
            if not v.is_running() or state["skip"]: break
            t0 = time.time()
            a415, a435 = r("d415"), r("d435"); q = np.r_[d.qpos[arm.qadr], d.qpos[gq]]
            with torch.no_grad():
                act = pol.select_action(P.obs_batch(np.stack([P.small(a415), P.small(a435)])[None], q[None], stats, dev))[0]
            cmd = (act * stats["a_sd"] + stats["a_mu"]).cpu().numpy().astype(float); arm.set_ctrl(cmd[:5], cmd[5])
            cmds.append(cmd[5]); cz.append(d.qpos[cq + 2] - twin.CUBE / 2)
            for _ in range(sub): mujoco.mj_step(m, d)
            for tc in P.closes_from(np.array(cmds)):
                if t == tc + 120 or (t == P.T_EP - 1 and t >= tc):
                    y = P.label_close(np.array(cz), tc); tried_n += 1; held_n += y
                    msgs.append(f"close at {tc / 30:.1f}s: {'HELD' if y else 'FAILED'}")
            phase = "open" if cmd[5] > P.MID else "closed"
            v.set_texts([(None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                          f"ACT policy (ckpt {a.ckpt})\nepisode\ntime\ngripper\n" + "\n".join(msgs),
                          f"\n{ep}\n{t / 30:4.1f} s\n{phase}\n" + "\n".join("" for _ in msgs)),
                         (None, mujoco.mjtGridPos.mjGRID_TOPRIGHT, "held so far", f"{held_n} / {tried_n}")])
            vw = v.viewport.width if v.viewport is not None else 1200
            v.set_images([(mujoco.MjrRect(0, 0, 400, 300), cv2.resize(a435, (400, 300))),
                          (mujoco.MjrRect(max(vw - 400, 410), 0, 400, 300), cv2.resize(a415, (400, 300)))])
            v.sync()
            time.sleep(max(0.0, (1 / 30) / a.speed - (time.time() - t0)))
        time.sleep(1.0); ep += 1
