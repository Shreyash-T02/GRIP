"""Review GRIP on the Addendum 3 sim rollouts: replays recorded ACT-policy episodes with GRIP's predictions.

  DISPLAY=:3 MUJOCO_GL=egl hardware/.venv-lr/bin/python -I hardware/sim/review_sim.py [--ckpt 20000|all] [--filter all|fa|miss|ok]

Replay, not live: every episode is re-rendered exactly from its recorded state (arm joints, gripper, cube pose; 30 Hz),
so no GPU / policy is needed. The GRIP numbers are the registered out-of-fold predictions (results/v2/sim_policy/oof.csv,
transformer h=0.5 and the exact-geometry oracle): the model that scored an episode never trained on its 4x4 cell.
The prediction is revealed only when the playhead reaches t_p = t_close - 0.5 s, as GRIP would see it.

Keys: Space pause | Left/Right step a frame (paused) | N / P next / previous episode | 1 all, 2 false alarms,
3 missed holds, 4 correct calls | S slow-motion around each close on/off | A stop at prediction time on/off |
+ / - speed | R restart episode | Esc quit.  Mouse: drag to orbit, wheel to zoom.
"""
import argparse, sys, time, tkinter as tk
from pathlib import Path
import numpy as np, pandas as pd, mujoco
from PIL import Image, ImageDraw, ImageFont, ImageTk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import twin  # noqa: E402
from grip_live.kin import Arm  # noqa: E402

ROOT = Path.home() / "grip"; ROLL = ROOT / "datasets/sim_policy/rollouts"; RES = ROOT / "results/v2/sim_policy"
FPS, H_PRED = 30, 15
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="20000"); ap.add_argument("--filter", default="all")
ap.add_argument("--speed", type=float, default=1.0); ap.add_argument("--width", type=int, default=1640)
ap.add_argument("--snap", nargs="*", help="save frames to png instead of opening a window: OUT.png T [T ...]")
a = ap.parse_args()

# ------------------------------------------------------------------ data
cl = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("closes_*.csv"))], ignore_index=True)
oof = pd.read_csv(RES / "oof.csv").set_index("attempt_id")
cl["p"] = cl.attempt_id.map(oof["tmv_h0.5"]); cl["p_or"] = cl.attempt_id.map(oof["oracle_h0.5"])
if a.ckpt != "all": cl = cl[cl.ckpt == int(a.ckpt)]


def kind(r):
    if not r.eligible or np.isnan(r.p): return "unscored"
    if r.p >= 0.5: return "ok" if r.y == 1 else "fa"
    return "ok" if r.y == 0 else "miss"


cl["kind"] = [kind(r) for r in cl.itertuples()]
EPIS = [(ro, ep, g.sort_values("t_close")) for (ro, ep), g in cl.groupby(["rollout", "episode"])]
FILT = {"all": "all episodes", "fa": "false alarms (GRIP said hold, it failed)", "miss": "missed holds (GRIP said fail, it held)",
        "ok": "correct calls"}
n_scored = int((cl.kind != "unscored").sum())

# ------------------------------------------------------------------ sim / rendering
m, d = twin.build(); arm = Arm(m, d)
cq = m.jnt_qposadr[m.joint("cube_free").id]; gq = m.jnt_qposadr[m.joint("gripper").id]
cube_g = m.geom("cube_geom").id; CUBE_RGBA = m.geom_rgba[cube_g].copy()
W = a.width; H = int(W * 0.56); VW, VH = int(W * 0.635), int(H * 0.70); SW = W - VW
m.vis.global_.offwidth, m.vis.global_.offheight = max(VW, 640), max(VH, 480)
view = mujoco.Renderer(m, VH, VW); IW = (SW - 30) // 2; IH = IW * 3 // 4; ins = mujoco.Renderer(m, IH, IW)
fc = mujoco.MjvCamera(); fc.lookat[:] = [0.19, 0.0, 0.05]; fc.distance = 0.42; fc.azimuth = 150; fc.elevation = -30

FD = "/usr/share/fonts/truetype/dejavu/"
F = {k: ImageFont.truetype(FD + ("DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf"), int(s * W / 1640))
     for k, (s, b) in dict(huge=(64, True), big=(30, True), mid=(22, True), txt=(20, False), sm=(16, False)).items()}
BG, PANEL, INK, MUTE = (16, 17, 26), (28, 30, 44), (236, 236, 244), (150, 152, 172)
GREEN, RED, AMBER, BLUE = (70, 205, 115), (240, 85, 75), (255, 196, 60), (110, 160, 255)
VERD = {"ok": ("CORRECT", GREEN), "fa": ("FALSE ALARM", RED), "miss": ("MISSED HOLD", AMBER), "unscored": ("NOT SCORED", MUTE)}

S = dict(i=-1, t=0, pause=False, slow=True, autostop=True, stop_left=0, filt=a.filter, drag=None, wait=0, img=None,
         speed=a.speed)


def episodes():
    if S["filt"] == "all": return EPIS
    return [e for e in EPIS if (e[2].kind == S["filt"]).any()]


def load(step):
    E = episodes()
    if not E: return
    S["i"] = (S["i"] + step) % len(E); ro, ep, g = E[S["i"]]
    z = np.load(ROLL / ro / f"ep_{ep:03d}.npz")
    S.update(ro=ro, ep=ep, g=g, q=z["q"], cube=z["cube"], cmd=z["cmd"], t=0, wait=0, stop_left=0,
             cz=(z["cube"][:, 2] - twin.CUBE / 2) * 100, stopped=set())
    fc.lookat[:] = [z["start"][0], z["start"][1], 0.05]


def set_state(t):
    d.qpos[arm.qadr] = S["q"][t, :5]; d.qpos[gq] = S["q"][t, 5]; d.qpos[cq:cq + 7] = S["cube"][t]
    mujoco.mj_forward(m, d)


def current_close(t):
    """The close the viewer is 'about': the next one ahead, else the last one already happened."""
    g = S["g"]; ahead = g[g.t_close + 30 >= t]
    return (ahead if len(ahead) else g).iloc[0]


def phase(t, r):
    tc, tp = int(r.t_close), int(r.t_close) - H_PRED
    if t < tp - 20: return "approaching the cube", MUTE
    if t < tp: return "GRIP predicts in %.1f s" % ((tp - t) / FPS), BLUE
    if t < tc: return "GRIP has predicted  -  close in %.1f s" % ((tc - t) / FPS), BLUE
    if t < tc + 6: return "gripper closing", INK
    if t < tc + 120 and t < len(S["q"]) - 1 and not resolved(t, r): return "lifting / holding: is it up 2 cm for 1 s?", INK
    return "outcome decided", INK


def resolved(t, r):
    tc = int(r.t_close); w = S["cz"][tc:t + 1] >= 2.0; run = best = 0
    for v in w: run = run + 1 if v else 0; best = max(best, run)
    return best >= 30 or t >= tc + 120


# ------------------------------------------------------------------ drawing
def bar(dr, x, y, w, h, p, col):
    dr.rounded_rectangle((x, y, x + w, y + h), 6, fill=(45, 48, 66))
    if p is not None: dr.rounded_rectangle((x, y, x + max(int(w * p), 12), y + h), 6, fill=col)
    dr.line((x + w // 2, y - 5, x + w // 2, y + h + 5), fill=INK, width=2)


def pcol(p): return GREEN if p >= 0.5 else RED


def compose():
    t = S["t"]; r = current_close(t); tc = int(r.t_close); tp = tc - H_PRED
    out_known = r.y in (0, 1) and resolved(t, r) and t >= tc
    m.geom_rgba[cube_g] = CUBE_RGBA if not out_known else ([0.45, 0.9, 0.55, 1] if r.y == 1 else [1, 0.5, 0.45, 1])
    set_state(t)
    view.update_scene(d, camera=fc); big = Image.fromarray(view.render())
    ins.update_scene(d, camera="d435"); wr = Image.fromarray(ins.render())
    ins.update_scene(d, camera="d415"); sc = Image.fromarray(ins.render())
    im = Image.new("RGB", (W, H), BG); im.paste(big, (0, 0)); dr = ImageDraw.Draw(im)
    s = W / 1640

    # --- top-left banner on the 3D view
    E = episodes()
    dr.rectangle((0, 0, VW, int(44 * s)), fill=(0, 0, 0))
    dr.text((int(14 * s), int(8 * s)), f"Episode {S['i'] + 1}/{len(E)}   ({S['ro'].replace('act100_', 'ckpt ').replace('_s2', '')}, start {S['ep']})",
            font=F["mid"], fill=INK)
    dr.text((VW - int(14 * s), int(10 * s)), f"t = {t / FPS:4.1f} s", font=F["mid"], fill=INK, anchor="ra")
    ph, pc = phase(t, r)
    dr.rectangle((0, VH - int(52 * s), VW, VH), fill=(0, 0, 0))
    dr.text((int(14 * s), VH - int(42 * s)), ph, font=F["big"], fill=pc)
    tags = ("PAUSED  " if S["pause"] else "") + (f"{S['speed']:.2g}x" if S["speed"] != 1 else "") + \
           ("  slow-mo" if in_slow(t) and S["slow"] else "")
    dr.text((VW - int(14 * s), VH - int(38 * s)), tags, font=F["mid"], fill=AMBER, anchor="ra")

    # --- right panel: cameras
    x0 = VW + 10; y = int(8 * s)
    dr.text((x0, y), "wrist camera", font=F["txt"], fill=MUTE); dr.text((x0 + IW + 10, y), "scene camera", font=F["txt"], fill=MUTE)
    y += int(28 * s); im.paste(wr, (x0, y)); im.paste(sc, (x0 + IW + 10, y)); y += IH + int(12 * s)
    dr.text((x0, y), "these two images are all GRIP sees", font=F["sm"], fill=MUTE); y += int(30 * s)

    # --- right panel: the prediction
    px1 = W - 10; dr.rounded_rectangle((x0, y, px1, VH), 12, fill=PANEL); yy = y + int(14 * s)
    k = len(S["g"]); kk = list(S["g"].attempt_id).index(r.attempt_id) + 1
    dr.text((x0 + 16, yy), f"Will this grasp hold?" + (f"   (close {kk} of {k})" if k > 1 else ""), font=F["mid"], fill=INK)
    yy += int(42 * s); bw = px1 - x0 - 32
    if r.kind == "unscored":
        dr.text((x0 + 16, yy), "close too late in the episode to score", font=F["txt"], fill=MUTE); yy += int(70 * s)
    elif t < tp:
        dr.text((x0 + 16, yy), "GRIP:  waiting for t = close - 0.5 s", font=F["txt"], fill=MUTE); yy += int(34 * s)
        bar(dr, x0 + 16, yy, bw, int(22 * s), None, MUTE); yy += int(56 * s)
    else:
        dr.text((x0 + 16, yy + int(8 * s)), "GRIP", font=F["big"], fill=INK)
        dr.text((x0 + int(120 * s), yy - int(10 * s)), f"{100 * r.p:.0f}%", font=F["huge"], fill=pcol(r.p))
        dr.text((x0 + int(300 * s), yy + int(4 * s)), "says HOLD" if r.p >= 0.5 else "says FAIL", font=F["big"], fill=pcol(r.p))
        yy += int(74 * s); bar(dr, x0 + 16, yy, bw, int(22 * s), r.p, pcol(r.p)); yy += int(34 * s)
        dr.text((x0 + 16, yy), f"exact-geometry oracle: {100 * r.p_or:.0f}%", font=F["txt"], fill=MUTE); yy += int(36 * s)
    dr.text((x0 + 16, yy), "Outcome:", font=F["big"], fill=INK)
    if r.y not in (0, 1): dr.text((x0 + int(190 * s), yy), "episode ends first", font=F["big"], fill=MUTE)
    elif not out_known: dr.text((x0 + int(190 * s), yy + int(4 * s)), "known when the cube stays up 1 s, or after 4 s", font=F["txt"], fill=MUTE)
    else:
        dr.text((x0 + int(190 * s), yy), "HELD" if r.y == 1 else "NOT HELD", font=F["big"], fill=GREEN if r.y == 1 else RED)
        if r.kind != "unscored":
            v, c = VERD[r.kind]; yy += int(48 * s)
            dr.rounded_rectangle((x0 + 16, yy, x0 + 16 + int(260 * s), yy + int(44 * s)), 8, fill=c)
            dr.text((x0 + 16 + int(130 * s), yy + int(22 * s)), v, font=F["big"], fill=BG, anchor="mm")

    # --- bottom: timeline
    ty0 = H - int(220 * s); L, R_ = int(70 * s), W - int(30 * s); T = len(S["q"])
    X = lambda u: L + (R_ - L) * u / (T - 1)
    gy0, gy1 = ty0 + int(52 * s), H - int(36 * s); zmax = 8.0
    Y = lambda cm: gy1 - (gy1 - gy0) * min(max(cm, 0), zmax) / zmax
    dr.text((10, ty0 + 4), "Timeline   cube height (cm, white)   gripper (blue band = closed)   held = at least 2 cm for 1 s within 4 s of the close",
            font=F["sm"], fill=MUTE)
    for c in S["g"].itertuples():
        tcc = int(c.t_close); col = GREEN if c.y == 1 else (RED if c.y == 0 else MUTE)
        dr.rectangle((X(tcc), gy0, X(min(tcc + 120, T - 1)), gy1), fill=(30, 34, 48))
        dr.line((X(tcc - H_PRED), gy0 - 6, X(tcc - H_PRED), gy1), fill=BLUE, width=2)
        dr.text((X(tcc - H_PRED) - 4, gy0 - 6), "GRIP", font=F["sm"], fill=BLUE, anchor="rb")
        dr.line((X(tcc), gy0 - 6, X(tcc), gy1), fill=col, width=3)
        dr.text((X(tcc) + 4, gy0 - 6), "close", font=F["sm"], fill=col, anchor="lb")
    closed = S["cmd"][:, 5] < (twin.GRIP_OPEN + twin.GRIP_CLOSED) / 2
    for u in np.where(closed)[0]: dr.line((X(u), gy1 + 4, X(u) + 2, gy1 + 4), fill=BLUE, width=int(8 * s))
    dr.line((L, Y(2.0), R_, Y(2.0)), fill=(90, 90, 110), width=1); dr.text((L - 6, Y(2.0)), "2 cm", font=F["sm"], fill=MUTE, anchor="rm")
    dr.text((L - 6, Y(zmax)), f"{zmax:.0f}", font=F["sm"], fill=MUTE, anchor="rm"); dr.text((L - 6, Y(0)), "0", font=F["sm"], fill=MUTE, anchor="rm")
    pts = [(X(u), Y(S["cz"][u])) for u in range(T)]; dr.line(pts, fill=(120, 120, 135), width=2)
    dr.line(pts[:t + 1], fill=INK, width=3)
    dr.line((X(t), gy0 - 10, X(t), gy1 + 10), fill=AMBER, width=3)
    for i in range(0, T, 30): dr.text((X(i), gy1 + int(14 * s)), f"{i // 30}s", font=F["sm"], fill=MUTE, anchor="ma")
    dr.text((10, VH + int(10 * s)), f"showing: {FILT[S['filt']]}", font=F["txt"], fill=AMBER)
    dr.text((W - 10, VH + int(12 * s)), "space pause   ←→ step   N/P episode   1 all  2 false alarms  3 missed  4 correct   S slow-mo   A auto-stop   +/- speed   R restart",
            font=F["sm"], fill=MUTE, anchor="ra")
    return im


def in_slow(t):
    return any(int(c.t_close) - H_PRED - 9 <= t <= int(c.t_close) + 20 for c in S["g"].itertuples())


# ------------------------------------------------------------------ loop
if a.snap:
    load(1)
    for t in map(int, a.snap[1:]):
        S["t"] = t; compose().save(a.snap[0].replace(".png", f"_{t}.png"))
    sys.exit()
root = tk.Tk(); root.title("GRIP sim review"); root.configure(bg="#10111a"); lab = tk.Label(root, bd=0); lab.pack()


def tick():
    t0 = time.time(); T = len(S["q"]); dt = 1 / FPS / S["speed"]
    if S["slow"] and in_slow(S["t"]): dt *= 3
    if not S["pause"]:
        if S["stop_left"] > 0: S["stop_left"] -= 1
        elif S["t"] < T - 1:
            S["t"] += 1
            if S["autostop"] and any(S["t"] == int(c.t_close) - H_PRED and c.kind != "unscored" for c in S["g"].itertuples()) \
                    and S["t"] not in S["stopped"]:
                S["stopped"].add(S["t"]); S["stop_left"] = int(1.8 / dt)
        elif S["wait"] < 45: S["wait"] += 1
        else: load(1)
    S["img"] = ImageTk.PhotoImage(compose()); lab.configure(image=S["img"])
    root.after(max(1, int(1000 * (dt - (time.time() - t0)))), tick)


def key(e):
    k = e.keysym.lower(); T = len(S["q"])
    if k == "space": S["pause"] = not S["pause"]
    elif k == "right": S["t"] = min(S["t"] + 1, T - 1)
    elif k == "left": S["t"] = max(S["t"] - 1, 0)
    elif k == "n": load(1)
    elif k == "p": load(-1)
    elif k == "r": S.update(t=0, stopped=set(), stop_left=0)
    elif k == "s": S["slow"] = not S["slow"]
    elif k == "a": S["autostop"] = not S["autostop"]
    elif k in ("plus", "equal", "kp_add"): S["speed"] = min(S["speed"] * 1.5, 8)
    elif k in ("minus", "kp_subtract"): S["speed"] = max(S["speed"] / 1.5, 0.1)
    elif k in "1234" and k:
        S["filt"] = ["all", "fa", "miss", "ok"][int(k) - 1]; S["i"] = -1; load(1)
    elif k == "escape": root.destroy()


def press(e): S["drag"] = (e.x, e.y)


def motion(e):
    if S["drag"] is None or e.x > VW or e.y > VH: return
    dx, dy = e.x - S["drag"][0], e.y - S["drag"][1]; S["drag"] = (e.x, e.y)
    fc.azimuth -= 0.4 * dx; fc.elevation = float(np.clip(fc.elevation - 0.4 * dy, -89, 5))


def wheel(e):
    up = getattr(e, "delta", 0) > 0 or getattr(e, "num", 0) == 4
    fc.distance = float(np.clip(fc.distance * (0.9 if up else 1.1), 0.15, 2.5))


root.bind("<Key>", key); lab.bind("<ButtonPress-1>", press); lab.bind("<B1-Motion>", motion)
lab.bind("<ButtonRelease-1>", lambda e: S.update(drag=None))
lab.bind("<MouseWheel>", wheel); lab.bind("<Button-4>", wheel); lab.bind("<Button-5>", wheel)
load(1); print(f"{len(EPIS)} episodes, {len(cl)} closes ({n_scored} scored); filter {S['filt']}: {len(episodes())}", flush=True)
root.after(10, tick); root.mainloop()
