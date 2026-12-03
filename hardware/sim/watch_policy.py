"""Watch the Addendum 3 ACT policy run live in the MuJoCo twin (needs a display, e.g. VNC :3).

  DISPLAY=:3 MUJOCO_GL=egl hardware/.venv-lr/bin/python -I hardware/sim/watch_policy.py [--ckpt 20000] [--speed 1.0]

All images are rendered on the GPU (EGL) and shown in a plain Tk window, so it runs in real time on a VNC desktop
(the MuJoCo viewer would be drawn in software there). Runs the policy closed loop on the registered rollout starts
(seed 2), episode after episode.
Left: 3D view. Right: wrist camera (top) and scene camera (bottom), the images the policy and GRIP see.
Mouse: drag to orbit, wheel to zoom. Keys: Space pause/resume, Right next episode, Esc quit.
"""
import argparse, sys, time, tkinter as tk
from pathlib import Path
import numpy as np
import torch, mujoco
from PIL import Image, ImageDraw, ImageTk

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

m, d = twin.build(); arm = Arm(m, d)
VW, VH = 880, 660
m.vis.global_.offwidth, m.vis.global_.offheight = VW, VH          # only the size of the offscreen buffer
cams = twin.Renderer(m, d, 320, 240); view = mujoco.Renderer(m, VH, VW)
fc = mujoco.MjvCamera(); fc.lookat[:] = [0.17, 0.0, 0.06]; fc.distance = 0.62; fc.azimuth = 145; fc.elevation = -28
cq = m.jnt_qposadr[m.joint("cube_free").id]; gq = m.jnt_qposadr[m.joint("gripper").id]; sub = int(round(1 / (30 * m.opt.timestep)))
rng = np.random.default_rng(2); starts = [twin.sample_cube(rng) for _ in range(150)]

S = dict(ep=a.start - 1, t=P.T_EP, pause=False, held=0, tried=0, msgs=[], cmds=[], cz=[], img=None, drag=None, wait=0)


def reset_episode():
    S["ep"] += 1; xy, yaw = starts[S["ep"] % 150]; mujoco.mj_resetData(m, d)
    d.qpos[cq:cq + 3] = [xy[0], xy[1], twin.CUBE / 2]; d.qpos[cq + 3:cq + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qpos[arm.qadr] = P.Q_HOME; d.qpos[gq] = GRIP_OPEN; arm.set_ctrl(P.Q_HOME, GRIP_OPEN); mujoco.mj_forward(m, d)
    pol.reset(); S.update(t=0, msgs=[], cmds=[], cz=[])


def step():
    t = S["t"]; q = np.r_[d.qpos[arm.qadr], d.qpos[gq]]
    a415, a435 = cams("d415"), cams("d435")
    with torch.no_grad():
        act = pol.select_action(P.obs_batch(np.stack([P.small(a415), P.small(a435)])[None], q[None], stats, dev))[0]
    cmd = (act * stats["a_sd"] + stats["a_mu"]).cpu().numpy().astype(float); arm.set_ctrl(cmd[:5], cmd[5])
    S["cmds"].append(cmd[5]); S["cz"].append(d.qpos[cq + 2] - twin.CUBE / 2)
    for _ in range(sub): mujoco.mj_step(m, d)
    for tc in P.closes_from(np.array(S["cmds"])):
        if t == tc + 120 or (t == P.T_EP - 1 and t >= tc):
            y = P.label_close(np.array(S["cz"]), tc); S["tried"] += 1; S["held"] += y
            S["msgs"].append((f"close at {tc / 30:.1f} s: " + ("HELD" if y else "FAILED"), (60, 200, 90) if y else (235, 80, 70)))
    S["t"] = t + 1
    return a415, a435, cmd[5] > P.MID


def compose(a415, a435, is_open):
    view.update_scene(d, camera=fc); big = Image.fromarray(view.render())
    canvas = Image.new("RGB", (VW + 330, VH), (18, 19, 28)); canvas.paste(big, (0, 0))
    canvas.paste(Image.fromarray(a435), (VW + 5, 26)); canvas.paste(Image.fromarray(a415), (VW + 5, 26 + 240 + 30))
    dr = ImageDraw.Draw(canvas)
    dr.text((VW + 8, 8), "wrist camera", fill=(220, 220, 230)); dr.text((VW + 8, 26 + 240 + 12), "scene camera", fill=(220, 220, 230))
    dr.rectangle((0, 0, 330, 24 + 18 * (3 + len(S["msgs"]))), fill=(0, 0, 0))
    lines = [(f"ACT policy, checkpoint {a.ckpt}", (255, 215, 0)),
             (f"episode {S['ep']}   t = {S['t'] / 30:4.1f} s   gripper {'open' if is_open else 'CLOSED'}", (230, 230, 230)),
             (f"held so far: {S['held']} / {S['tried']} closes" + ("   [paused]" if S["pause"] else ""), (230, 230, 230))] + S["msgs"]
    for i, (s, c) in enumerate(lines): dr.text((8, 6 + 18 * i), s, fill=c)
    dr.text((VW + 8, VH - 46), "drag: orbit   wheel: zoom\nspace: pause   right: next   esc: quit", fill=(150, 150, 165))
    return canvas


root = tk.Tk(); root.title("GRIP sim: ACT policy live"); lab = tk.Label(root, bd=0); lab.pack()
last = dict(imgs=None)


def tick():
    t0 = time.time()
    if not S["pause"]:
        if S["t"] >= P.T_EP:
            if S["wait"] <= 0: reset_episode(); S["wait"] = 30
            else: S["wait"] -= 1
        if S["t"] < P.T_EP: last["imgs"] = step()
    if last["imgs"] is not None:
        S["img"] = ImageTk.PhotoImage(compose(*last["imgs"])); lab.configure(image=S["img"])
    root.after(max(1, int(1000 * ((1 / 30) / a.speed - (time.time() - t0)))), tick)


def key(e):
    if e.keysym == "space": S["pause"] = not S["pause"]
    elif e.keysym == "Right": S["t"] = P.T_EP; S["wait"] = 0
    elif e.keysym == "Escape": root.destroy()


def press(e): S["drag"] = (e.x, e.y)


def motion(e):
    if S["drag"] is None: return
    dx, dy = e.x - S["drag"][0], e.y - S["drag"][1]; S["drag"] = (e.x, e.y)
    fc.azimuth -= 0.4 * dx; fc.elevation = float(np.clip(fc.elevation - 0.4 * dy, -89, 5))


def wheel(e):
    up = getattr(e, "delta", 0) > 0 or getattr(e, "num", 0) == 4
    fc.distance = float(np.clip(fc.distance * (0.9 if up else 1.1), 0.2, 2.5))


root.bind("<Key>", key); lab.bind("<ButtonPress-1>", press); lab.bind("<B1-Motion>", motion)
lab.bind("<ButtonRelease-1>", lambda e: S.update(drag=None))
lab.bind("<MouseWheel>", wheel); lab.bind("<Button-4>", wheel); lab.bind("<Button-5>", wheel)
root.after(10, tick); root.mainloop()
