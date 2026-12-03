"""Addendum 3 (splits/protocol_v2_addendum3.json): a learned ACT policy in the MuJoCo twin, rolled out to make
policy-generated closes with physics-truth labels for GRIP.

  export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<free>
  nice -n 10 hardware/.venv-lr/bin/python -I hardware/sim/policy_sim.py demos            # 100 held scripted demos
  ... policy_sim.py train [--n-demos 100 --steps 30000 --tag act100]                      # ACT, checkpoints per protocol
  ... policy_sim.py rollout --ckpt 30000 [--tag act100 --seed 2 --n 150]                   # closed-loop rollouts
  ... policy_sim.py summary                                                                # closes / held per checkpoint

Data: ~/grip/datasets/sim_policy/ (not in git). Rollout close tables: results/v2/sim_policy/.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import twin  # noqa: E402
from grip_live.kin import Arm, GRIP_OPEN, GRIP_CLOSED  # noqa: E402

ROOT = HERE.parents[1]
DATA = ROOT / "datasets" / "sim_policy"; RES = ROOT / "results" / "v2" / "sim_policy"
FPS, T_EP, CHUNK, NACT = 30, 300, 50, 25
MID = (GRIP_OPEN + GRIP_CLOSED) / 2
PH, PW = 120, 160                      # policy image size
FEAT_OFFS = [-int(round(m * 7.5)) for m in range(16)]
REVIEW_OFFS = [15, 45]
Q_HOME = np.array([0, -1.2, 1.2, 0.6, 0.0])


def small(img):
    import cv2
    return cv2.resize(img, (PW, PH), interpolation=cv2.INTER_AREA)


def nominal_pert(rng):
    return dict(dx=float(rng.normal(0, 0.002)), dy=float(rng.normal(0, 0.002)), dz=float(rng.normal(0, 0.002)),
                dyaw=float(rng.normal(0, np.radians(3))))


# ------------------------------------------------------------------ demos
def cmd_demos(a):
    out = DATA / "demos"; out.mkdir(parents=True, exist_ok=True)
    m, d = twin.build(); r = twin.Renderer(m, d, 320, 240); rng = np.random.default_rng(1)
    kept, tried, t0 = 0, 0, time.time()
    while kept < a.n:
        xy, yaw = twin.sample_cube(rng); p = nominal_pert(rng); tried += 1
        res = twin.grasp_trial(m, d, xy, yaw, p, render=r)
        if not res["held"]: continue
        L = res["log"]
        img = np.stack([np.stack([small(f) for f in L["frames"][c]]) for c in ("d415", "d435")], 1)  # (T,2,H,W,3)
        np.savez(out / f"demo_{kept:03d}.npz", img=img, state=np.array(L["q"], np.float32),
                 action=np.array(L["cmd"], np.float32), t_close=res["t_close"], cube=np.r_[xy, yaw], pert=json.dumps(p))
        kept += 1
    json.dump(dict(kept=kept, tried=tried, seed=1, seconds=round(time.time() - t0)), open(out / "meta.json", "w"), indent=1)
    print(f"demos: {kept} held of {tried} tried ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ policy
def make_policy(stats, dev):
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.configs.types import PolicyFeature, FeatureType
    cfg = ACTConfig(
        input_features={"observation.images.scene": PolicyFeature(FeatureType.VISUAL, (3, PH, PW)),
                        "observation.images.wrist": PolicyFeature(FeatureType.VISUAL, (3, PH, PW)),
                        "observation.state": PolicyFeature(FeatureType.STATE, (6,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))},
        chunk_size=CHUNK, n_action_steps=NACT, optimizer_lr=1e-4, optimizer_lr_backbone=1e-5,
        optimizer_weight_decay=1e-4, device=dev)
    return ACTPolicy(cfg).to(dev)


IMN_M = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
IMN_S = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def obs_batch(img2, state, stats, dev):
    """img2 (B,2,H,W,3) uint8, state (B,6) -> normalized policy batch."""
    import torch
    x = torch.from_numpy(img2).to(dev).permute(0, 1, 4, 2, 3).float() / 255
    x = (x - torch.from_numpy(IMN_M).to(dev)) / torch.from_numpy(IMN_S).to(dev)
    s = (torch.from_numpy(np.asarray(state, np.float32)).to(dev) - stats["s_mu"]) / stats["s_sd"]
    return {"observation.images.scene": x[:, 0], "observation.images.wrist": x[:, 1], "observation.state": s}


def cmd_train(a):
    import torch
    dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0)
    files = sorted((DATA / "demos").glob("demo_*.npz"))[:a.n_demos]
    D = [dict(np.load(f)) for f in files]
    S = np.concatenate([e["state"] for e in D]); A = np.concatenate([e["action"] for e in D])
    st = dict(s_mu=S.mean(0), s_sd=S.std(0) + 1e-3, a_mu=A.mean(0), a_sd=A.std(0) + 1e-3)
    stats = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in st.items()}
    pol = make_policy(stats, dev); pol.train()
    opt = torch.optim.AdamW(pol.get_optim_params(), lr=1e-4, weight_decay=1e-4)
    out = DATA / "policies" / a.tag; out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "stats.npz", **st)
    lens = np.array([len(e["state"]) for e in D]); saves = set(a.saves); t0 = time.time(); log = []
    for step in range(1, a.steps + 1):
        ei = rng.integers(0, len(D), 32); ti = (rng.random(32) * lens[ei]).astype(int)
        img = np.stack([D[e]["img"][t] for e, t in zip(ei, ti)]); st_ = np.stack([D[e]["state"][t] for e, t in zip(ei, ti)])
        act = np.zeros((32, CHUNK, 6), np.float32); pad = np.zeros((32, CHUNK), bool)
        for b, (e, t) in enumerate(zip(ei, ti)):
            seg = D[e]["action"][t:t + CHUNK]; act[b, :len(seg)] = seg; act[b, len(seg):] = seg[-1]; pad[b, len(seg):] = True
        batch = obs_batch(img, st_, stats, dev)
        batch["action"] = (torch.from_numpy(act).to(dev) - stats["a_mu"]) / stats["a_sd"]
        batch["action_is_pad"] = torch.from_numpy(pad).to(dev)
        loss, ld = pol.forward(batch); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 10.0); opt.step()
        if step % 500 == 0:
            log.append(dict(step=step, **ld, s=round(time.time() - t0))); print(log[-1], flush=True)
        if step in saves:
            torch.save(pol.state_dict(), out / f"ckpt_{step}.pt")
    json.dump(dict(n_demos=len(D), steps=a.steps, log=log), open(out / "train_log.json", "w"), indent=1)


# ------------------------------------------------------------------ rollouts
def closes_from(cmd_grip):
    """Ticks where the commanded gripper crosses below MID from above (a new close needs a re-open first)."""
    out, armed = [], cmd_grip[0] > MID
    for t, g in enumerate(cmd_grip):
        if armed and g < MID: out.append(t); armed = False
        elif g > MID: armed = True
    return out


def label_close(cube_bottom, tc):
    w = cube_bottom[tc:tc + 121] >= 0.02; run = 0
    for v in w:
        run = run + 1 if v else 0
        if run >= 30: return 1
    return 0


def cmd_rollout(a):
    import torch, mujoco
    from grip_live.kin import GRASP_OFF, GRASP_DZ
    dev = "cuda"; pdir = DATA / "policies" / a.tag
    st = dict(np.load(pdir / "stats.npz")); stats = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in st.items()}
    pol = make_policy(stats, dev); pol.load_state_dict(torch.load(pdir / f"ckpt_{a.ckpt}.pt", map_location=dev)); pol.eval()
    name = f"{a.tag}_c{a.ckpt}_s{a.seed}"; out = DATA / "rollouts" / name; out.mkdir(parents=True, exist_ok=True)
    m, d = twin.build(); r = twin.Renderer(m, d, 320, 240); arm = Arm(m, d)
    cq = m.jnt_qposadr[m.joint("cube_free").id]; gq = m.jnt_qposadr[m.joint("gripper").id]
    sub = int(round(1 / (FPS * m.opt.timestep)))
    starts_rng = np.random.default_rng(a.seed); starts = [twin.sample_cube(starts_rng) for _ in range(a.n)]
    rows, t0 = [], time.time()
    for ep, (xy, yaw) in enumerate(starts):
        mujoco.mj_resetData(m, d)
        d.qpos[cq:cq + 3] = [xy[0], xy[1], twin.CUBE / 2]; d.qpos[cq + 3:cq + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qpos[arm.qadr] = Q_HOME; d.qpos[gq] = GRIP_OPEN; arm.set_ctrl(Q_HOME, GRIP_OPEN); mujoco.mj_forward(m, d)
        pol.reset(); frames = {c: [] for c in ("d415", "d435")}; Q, CMD, CUBE, JAW = [], [], [], []
        for t in range(T_EP):
            f = {c: r(c) for c in frames}
            for c in frames: frames[c].append(f[c])
            q = np.r_[d.qpos[arm.qadr], d.qpos[gq]]
            img2 = np.stack([small(f["d415"]), small(f["d435"])])[None]
            with torch.no_grad():
                act = pol.select_action(obs_batch(img2, q[None], stats, dev))[0]
            cmd = (act * stats["a_sd"] + stats["a_mu"]).cpu().numpy().astype(np.float64)
            arm.set_ctrl(cmd[:5], cmd[5])
            Q.append(q); CMD.append(cmd)
            R = d.site_xmat[arm.site].reshape(3, 3); jc = d.site_xpos[arm.site] + GRASP_OFF * R[:, 2] + np.array([0, 0, GRASP_DZ])
            CUBE.append(np.r_[d.qpos[cq:cq + 7]]); JAW.append(np.r_[jc, R[:, 2]])
            for _ in range(sub): mujoco.mj_step(m, d)
        Q, CMD, CUBE, JAW = map(np.array, (Q, CMD, CUBE, JAW))
        cube_bottom = CUBE[:, 2] - twin.CUBE / 2
        cl = closes_from(CMD[:, 5]); keep_t = set(range(0, T_EP, 10))
        for k, tc in enumerate(cl):
            elig = tc >= 15 and tc + 120 <= T_EP - 1
            y = label_close(cube_bottom, tc) if tc + 120 <= T_EP - 1 else -1
            rows.append(dict(attempt_id=f"{name}_e{ep:03d}_k{k}", rollout=name, tag=a.tag, ckpt=a.ckpt, seed=a.seed, episode=ep,
                             attempt_k=k, t_close=tc, eligible=bool(elig), y=y, cube_x=xy[0], cube_y=xy[1], cube_yaw=yaw,
                             n_closes=len(cl)))
            keep_t |= {min(max(tc + o, 0), T_EP - 1) for o in FEAT_OFFS + REVIEW_OFFS}
        kt = np.array(sorted(keep_t))
        np.savez_compressed(out / f"ep_{ep:03d}.npz", ticks=kt, d415=np.stack([frames["d415"][i] for i in kt]),
                            d435=np.stack([frames["d435"][i] for i in kt]), q=Q, cmd=CMD, cube=CUBE, jaw=JAW,
                            closes=np.array(cl, int), start=np.r_[xy, yaw])
        if (ep + 1) % 10 == 0:
            import pandas as pd
            df = pd.DataFrame(rows); e = df[df.eligible]
            print(f"{name} ep {ep + 1}/{a.n}: closes {len(df)} eligible {len(e)} held {int(e.y.sum())} ({time.time() - t0:.0f}s)", flush=True)
    import pandas as pd
    RES.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(RES / f"closes_{name}.csv", index=False)
    # episode-level success (any held close), for the policy description
    print(f"done {name}: {time.time() - t0:.0f}s")


def cmd_summary(a):
    import pandas as pd
    df = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("closes_*.csv"))])
    e = df[df.eligible]
    g = df.groupby("rollout").agg(episodes=("episode", "nunique"), closes=("y", "size"))
    g["eligible"] = e.groupby("rollout").size(); g["held"] = e.groupby("rollout").y.sum()
    g["ep_success"] = e[e.y == 1].groupby("rollout").episode.nunique() / g.episodes
    print(g.fillna(0).to_string()); print("total eligible", len(e), "held", int(e.y.sum()), "fail", int((e.y == 0).sum()))
    g.to_csv(RES / "rollout_summary.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("demos"); p.add_argument("--n", type=int, default=100)
    p = sp.add_parser("train"); p.add_argument("--n-demos", type=int, default=100); p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--saves", type=lambda s: [int(x) for x in s.split(",")], default=[5000, 10000, 20000, 30000]); p.add_argument("--tag", default="act100")
    p = sp.add_parser("rollout"); p.add_argument("--ckpt", type=int, required=True); p.add_argument("--tag", default="act100")
    p.add_argument("--seed", type=int, default=2); p.add_argument("--n", type=int, default=150)
    sp.add_parser("summary")
    a = ap.parse_args(); {"demos": cmd_demos, "train": cmd_train, "rollout": cmd_rollout, "summary": cmd_summary}[a.cmd](a)
