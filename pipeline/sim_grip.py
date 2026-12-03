"""Addendum 3 (splits/protocol_v2_addendum3.json): GRIP on ACT-policy closes in the MuJoCo twin.

  CUDA_VISIBLE_DEVICES=<free> nice -n 10 hardware/.venv-lr/bin/python -I pipeline/sim_grip.py features  # -> features_sim/
  ... pipeline/sim_grip.py eval        # constant / logreg_mv / tmv (h 0, 0.5, 1.0) / oracle -> results/v2/sim_policy/
  ... pipeline/sim_grip.py sheets      # review sheets of tmv false positives (scene + wrist, t_p-1 .. t_close+1.5 s)

Features are the features_v2 recipe unchanged (pad_resize -> DINOv2-B [CLS; mean patch]); 2 cameras (0 = scene d415,
1 = wrist d435). The models are train_v2's own code, pointed at features_sim/ (train_v2.FEAT).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

ROOT = Path.home() / "grip"
sys.path.insert(0, str(ROOT / "pipeline"))
import train_v2 as T  # noqa: E402

DATA = ROOT / "datasets" / "sim_policy" / "rollouts"; RES = ROOT / "results" / "v2" / "sim_policy"
FEAT = ROOT / "features_sim"; SEED = 4672; CUBE = 0.03
OFFS = [-int(round(m * 7.5)) for m in range(16)]


def closes():
    df = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("closes_*.csv"))], ignore_index=True)
    df = df[df.eligible].reset_index(drop=True)
    r = np.hypot(df.cube_x, df.cube_y); th = np.arctan2(df.cube_y, df.cube_x)
    rb = np.clip(((r - 0.16) / 0.11 * 4).astype(int), 0, 3); tb = np.clip(((th + 0.6) / 1.2 * 4).astype(int), 0, 3)
    df["group"] = (rb * 4 + tb).astype(int)
    return df


def ep_file(row): return DATA / row.rollout / f"ep_{row.episode:03d}.npz"


def cmd_features():
    import torch
    from features import pad_resize
    from features_live import Encoder
    df = closes(); enc = Encoder(); N = len(df)
    dino = np.zeros((N, 2, 16, 1536), np.float16); valid = np.zeros((N, 16), bool); fidx = np.zeros((N, 16), int)
    state = np.zeros((N, 16, 6), np.float32); action = np.zeros((N, 16, 6), np.float32)
    for i, r in df.iterrows():
        z = np.load(ep_file(r)); ticks = list(z["ticks"])
        want = [r.t_close + o for o in OFFS]; fidx[i] = want
        for m, t in enumerate(want):
            if t < 0: continue
            valid[i, m] = True; state[i, m] = z["q"][t]; action[i, m] = z["cmd"][t]
        ims = [pad_resize(z[c][ticks.index(t)]) for t in want if t >= 0 for c in ("d415", "d435")]
        fd, _ = enc(np.stack(ims)); fd = fd.reshape(-1, 2, 1536)
        k = 0
        for m in range(16):
            if valid[i, m]: dino[i, :, m] = fd[k]; k += 1
        if i % 50 == 0: print(f"features {i}/{N}", flush=True)
    FEAT.mkdir(exist_ok=True)
    np.save(FEAT / "dino_b14.npy", dino); np.save(FEAT / "resnet18.npy", np.zeros((N, 2, 16, 1), np.float16))
    np.save(FEAT / "valid.npy", valid); np.save(FEAT / "frame_idx.npy", fidx)
    np.save(FEAT / "state.npy", state); np.save(FEAT / "action.npy", action)
    df.assign(set=df.rollout, episode_index=df.episode)[["attempt_id", "set", "episode_index", "t_close", "group"]].to_csv(FEAT / "index.csv", index=False)
    df.to_csv(FEAT / "labels.csv", index=False)
    print("features done", N, "held", int(df.y.sum()))


def oracle_feats(df, h):
    """True geometry at t_close - h: cube centre in the jaw frame, |yaw diff| folded to [0, 45] deg, cube height, jaw speed."""
    X = []
    for _, r in df.iterrows():
        z = np.load(ep_file(r)); t = max(int(r.t_close - round(h * 30)), 3)
        cube, jaw = z["cube"][t], z["jaw"][t]; jc, ax = jaw[:3], jaw[3:]
        a = np.array([ax[0], ax[1], 0]); a /= np.linalg.norm(a) + 1e-9; b = np.cross([0, 0, 1], a)
        rel = cube[:3] - jc; rel = np.array([rel @ a, rel @ b, rel[2]])
        w, qz = cube[3], cube[6]; cyaw = 2 * np.arctan2(qz, w); gyaw = np.arctan2(a[1], a[0])
        dy = np.degrees(np.abs(cyaw - gyaw)) % 90; dy = min(dy, 90 - dy)
        sp = np.linalg.norm(z["jaw"][t, :3] - z["jaw"][t - 3, :3]) * 10
        X.append(np.r_[rel, np.abs(rel), dy, cube[2] - CUBE / 2, sp])
    return np.array(X)


def oracle_cv(X, y, folds):
    p = np.full(len(y), np.nan)
    for f in range(5):
        tr, te = folds != f, folds == f
        sc = StandardScaler().fit(X[tr]); p[te] = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
    return p


def cmd_eval():
    T.FEAT = FEAT
    lab = pd.read_csv(FEAT / "labels.csv"); idx = pd.read_csv(FEAT / "index.csv")
    d = idx.reset_index().rename(columns={"index": "row"}).merge(lab[["attempt_id", "y"]], on="attempt_id")
    folds = np.full(len(d), -1)
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(d, d.y, d.group)): folds[te] = k
    y, g = d.y.values, d.group.values
    out = d[["attempt_id", "group", "y"]].assign(fold=folds)
    out["constant"] = np.nan
    for f in range(5): out.loc[folds == f, "constant"] = y[folds != f].mean()
    F = T.Feats(0.5, 8, "dino")
    preds, _ = T.run_sklearn(T.ns(model="logreg_mv", cams=[0, 1]), d, F, folds); out["logreg_mv"] = preds[0]
    for h in (0.5, 0.0, 1.0):
        F = T.Feats(h, 8, "dino"); preds, _ = T.run_tmv(T.ns(model="tmv", cams=[0, 1], h=h), d, F, folds)
        out[f"tmv_h{h}"] = np.mean([preds[s] for s in range(3)], 0)
        for s in range(3): out[f"tmv_h{h}_s{s}"] = preds[s]
    for h in (0.5, 0.0):
        out[f"oracle_h{h}"] = oracle_cv(oracle_feats(lab.set_index("attempt_id").loc[d.attempt_id].reset_index(), h), y, folds)
    out.to_csv(RES / "oof.csv", index=False)
    rows = []
    for c in ["constant", "logreg_mv", "tmv_h0.0", "tmv_h0.5", "tmv_h1.0", "oracle_h0.5", "oracle_h0.0"]:
        lo, hi = T.boot(y, out[c].values, g); rows.append(dict(model=c, auroc=roc_auc_score(y, out[c]), lo=lo, hi=hi))
    pairs = [("tmv_h0.5", "logreg_mv"), ("tmv_h0.5", "constant"), ("tmv_h0.0", "tmv_h0.5"), ("tmv_h0.5", "tmv_h1.0"),
             ("oracle_h0.5", "tmv_h0.5"), ("oracle_h0.0", "oracle_h0.5")]
    for a_, b_ in pairs:
        lo, hi = T.boot(y, out[a_].values, g, q=out[b_].values)
        rows.append(dict(model=f"{a_} - {b_}", auroc=roc_auc_score(y, out[a_]) - roc_auc_score(y, out[b_]), lo=lo, hi=hi))
    m = pd.DataFrame(rows); m.to_csv(RES / "metrics.csv", index=False); print(m.round(3).to_string(index=False))
    fp = (out["tmv_h0.5"] >= 0.5) & (y == 0)
    info = dict(n=len(d), held=int(y.sum()), groups=int(d.group.nunique()), tmv_fp=int(fp.sum()),
                fp_oracle_says_held=int((fp & (out["oracle_h0.5"] >= 0.5)).sum()),
                fp_oracle_says_fail=int((fp & (out["oracle_h0.5"] < 0.5)).sum()),
                tmv_fn=int(((out["tmv_h0.5"] < 0.5) & (y == 1)).sum()),
                seed_sd_tmv_h05=float(np.std([roc_auc_score(y, out[f"tmv_h0.5_s{s}"]) for s in range(3)])))
    json.dump(info, open(RES / "summary.json", "w"), indent=1); print(info)


def cmd_sheets():
    from PIL import Image, ImageDraw
    o = pd.read_csv(RES / "oof.csv"); lab = pd.read_csv(FEAT / "labels.csv").set_index("attempt_id")
    o = o[(o["tmv_h0.5"] >= 0.5) & (o.y == 0)].sample(frac=1, random_state=SEED).head(12)
    offs = [-45, -15, 0, 15, 45]; W, H = 192, 144
    im = Image.new("RGB", (W * 10 + 8, H * len(o)), "white")
    for r, (_, row) in enumerate(o.iterrows()):
        L = lab.loc[row.attempt_id]; z = np.load(DATA / L.rollout / f"ep_{L.episode:03d}.npz"); ticks = list(z["ticks"])
        for k, cam in enumerate(["d435", "d415"]):
            for c, off in enumerate(offs):
                t = min(max(L.t_close + off, 0), 299); t = min(ticks, key=lambda u: abs(u - t))
                im.paste(Image.fromarray(z[cam][ticks.index(t)]).resize((W, H)), ((k * 5 + c) * W + 8 * k, r * H))
        ImageDraw.Draw(im).text((3, r * H + 2), f"{row.attempt_id[-12:]} p={row['tmv_h0.5']:.2f} or={row['oracle_h0.5']:.2f}", fill=(255, 0, 0))
    im.save(RES / "fp_sheet.png"); print("sheet", len(o))


if __name__ == "__main__":
    {"features": cmd_features, "eval": cmd_eval, "sheets": cmd_sheets}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
