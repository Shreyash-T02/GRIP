"""Addendum analyses A1-A7 (splits/protocol_v2_addendum1.json). Secondary/exploratory.

  python -I pipeline/extras_v2.py a1|a2|a3|a4|a5|a6|a7|all
Outputs: results/v2/addendum/  (runs in results/v2/addendum/runs/)
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
import train_v2 as T

ROOT = Path.home() / "grip"; ANN = ROOT / "annotations"; OUT = ROOT / "results" / "v2" / "addendum"; RUNS = OUT / "runs"
SEED = 4672


def gold():
    g = pd.read_csv(ANN / "gold_v2.csv"); g = g[~((g.label == "exclude") & (g.reason == "truncated"))]
    return g.set_index("attempt_id")


def auc_ci(y, p, grp):
    if len(set(y)) < 2: return dict(auroc=np.nan, lo=np.nan, hi=np.nan, n=len(y), pos=int(np.sum(y)))
    lo, hi = T.boot(np.asarray(y), np.asarray(p), np.asarray(grp))
    return dict(auroc=roc_auc_score(y, p), lo=lo, hi=hi, n=len(y), pos=int(np.sum(y)))


def ece(y, p, bins=10):
    b = np.clip((p * bins).astype(int), 0, bins - 1); e = 0.0
    for k in range(bins):
        m = b == k
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def run(**kw):
    out = kw.pop("out", RUNS)
    return T.cmd_run(T.ns(**kw), out=out)


def save(df, name):
    OUT.mkdir(parents=True, exist_ok=True); df = df.round(4); df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"--- {name}"); print(df.to_string(index=False))


# ------------------------------------------------------------------ A1 attempt sensitivity
def a1():
    det = pd.read_csv(ANN / "attempt_detector.csv").set_index("attempt_id").is_attempt
    G = gold(); rows = []
    for r in ["constant_h0.5", "logreg_mid_h0.5", "mlp_mid_h0.5", "logreg_mv_h0.5", "tmv_h0.5"]:
        o = pd.read_csv(T.RUNS / f"{r}.csv").set_index("attempt_id"); o["att"] = det.reindex(o.index).values
        rows.append(dict(run=r, subset="all_eligible", **auc_ci(o.y, o.p, o.group)))
        x = o[o.att]; rows.append(dict(run=r, subset="predicted_attempts", **auc_ci(x.y, x.p, x.group)))
    # retrain tmv on predicted attempts only
    def prep(d): d = d.copy(); d["train_ok"] = d.attempt_id.map(det).fillna(False).values; return d
    o = run(model="tmv", h=0.5, tag="tmv_h0.5_train_attempts", prep_d=prep, force=True).set_index("attempt_id")
    o["att"] = det.reindex(o.index).values; x = o[o.att]
    rows.append(dict(run="tmv_h0.5_train_attempts", subset="predicted_attempts", **auc_ci(x.y, x.p, x.group)))
    for r, oo in [("tmv_h0.5", pd.read_csv(T.RUNS / "tmv_h0.5.csv").set_index("attempt_id")), ("tmv_h0.5_train_attempts", o)]:
        z = oo.join(G[["label"]], how="inner"); z = z[z.label.isin(["success", "fail"])]
        rows.append(dict(run=r, subset="gold_real_attempts", **auc_ci((z.label == "success").astype(int), z.p, z.group)))
    save(pd.DataFrame(rows), "a1_attempt_sensitivity")


# ------------------------------------------------------------------ A2 calibration
def a2():
    o = run(model="tmv", h=0.5, tag="tmv_h0.5_cal", calibrate=True, force=True)
    G = gold(); rows = []
    sets = [("auto_all", o.y.values, o)]
    z = o.set_index("attempt_id").join(G[["label"]], how="inner"); z = z[z.label.isin(["success", "fail"])]
    sets.append(("gold_real_attempts", (z.label == "success").astype(int).values, z))
    for name, y, x in sets:
        for col in ["p", "p_cal"]:
            p = x[col].values
            rows.append(dict(subset=name, probs=col, auroc=roc_auc_score(y, p), brier=brier_score_loss(y, p), ece=ece(y, p),
                             bacc_at_0_5=balanced_accuracy_score(y, p >= 0.5), mean_p=p.mean(), prevalence=y.mean()))
    save(pd.DataFrame(rows), "a2_calibration")


# ------------------------------------------------------------------ A3 repeated CV
def distinct_fold_seeds(n=4, max_seed=200):
    """Seeds 1, 2, ... skipping any that reproduce an already-chosen fold assignment (incl. the registered one)."""
    d = T.load_labels(); seen = [tuple(T.get_folds(d))]; out = []
    for s in range(1, max_seed):
        f = tuple(T.get_folds(d, s))
        if f not in seen: seen.append(f); out.append(s)
        if len(out) == n: return out


def a3():
    rows = []
    for fs in [None] + distinct_fold_seeds():
        res = {}
        for m in ["tmv", "logreg_mv", "logreg_mid"]:
            if fs is None: o = pd.read_csv(T.RUNS / f"{m}_h0.5.csv")
            else: o = run(model=m, h=0.5, tag=f"{m}_h0.5_foldseed{fs}", fold_seed=fs)
            if o is None: o = pd.read_csv(RUNS / f"{m}_h0.5_foldseed{fs}.csv")
            res[m] = o.set_index("attempt_id")
            rows.append(dict(fold_seed=fs or SEED, model=m, auroc=roc_auc_score(o.y, o.p)))
        a, b = res["tmv"], res["logreg_mid"].loc[res["tmv"].index]
        lo, hi = T.boot(a.y.values, a.p.values, a.group.values, q=b.p.values)
        rows.append(dict(fold_seed=fs or SEED, model="diff_tmv_minus_logreg_mid", auroc=roc_auc_score(a.y, a.p) - roc_auc_score(a.y, b.p), lo=lo, hi=hi))
    df = pd.DataFrame(rows); save(df, "a3_repeated_cv")
    save(df.groupby("model").auroc.agg(["mean", "std", "min", "max"]).reset_index(), "a3_repeated_cv_summary")


# ------------------------------------------------------------------ A4 generalization
SPLITS = {"ACT->SmolVLA": (["actS", "actU", "act100U"], ["smolS"]), "SmolVLA->ACT": (["smolS"], ["actS", "actU", "act100U"]),
          "seen->unseen pos": (["actS", "smolS"], ["actU", "act100U"]), "unseen->seen pos": (["actU", "act100U"], ["actS", "smolS"])}


def a4():
    setof = pd.read_csv(ANN / "alkatt_attempts.csv").set_index("attempt_id")["set"]; rows = []
    for name, (trs, tes) in SPLITS.items():
        def folds_fn(d, tes=tes, trs=trs):
            s = d.attempt_id.map(setof).values
            f = np.where(np.isin(s, tes), 0, np.where(np.isin(s, trs), 1, 2)); return f
        def prep(d, trs=trs):
            d = d.copy(); d["train_ok"] = np.isin(d.attempt_id.map(setof).values, trs); return d
        for m in ["tmv", "logreg_mv", "logreg_mid"]:
            tag = f"{m}_h0.5_gen_{name.replace('->', '_to_').replace(' ', '')}"
            o = run(model=m, h=0.5, tag=tag, folds_fn=folds_fn, prep_d=prep, only_folds=[0])
            if o is None: o = pd.read_csv(RUNS / f"{tag}.csv")
            ref = pd.read_csv(T.RUNS / f"{m}_h0.5.csv").set_index("attempt_id").loc[o.attempt_id]
            rows.append(dict(split=name, model=m, **auc_ci(o.y, o.p, o.group),
                             in_dist_auroc=roc_auc_score(ref.y, ref.p) if ref.y.nunique() > 1 else np.nan))
    save(pd.DataFrame(rows), "a4_generalization")


# ------------------------------------------------------------------ A5 label quality / quantity / noise
def a5():
    G = gold(); rows = []
    hum = G.label.map({"success": 1, "fail": 0, "exclude": 0})
    conds = {"Q_human_gold": lambda d: d.assign(train_ok=d.attempt_id.isin(G.index), y_train=d.attempt_id.map(hum).fillna(-1).astype(int)),
             "Q_auto_gold": lambda d: d.assign(train_ok=d.attempt_id.isin(G.index))}
    for r in [0.05, 0.1, 0.2, 0.3]:
        def noisy(d, r=r):
            rng = np.random.default_rng(SEED); flip = rng.random(len(d)) < r
            return d.assign(y_train=np.where(flip, 1 - d.y.values, d.y.values))
        conds[f"Q_auto_all_noise{int(r * 100)}"] = noisy
    for m in ["tmv", "logreg_mv"]:
        evals = {"Q_auto_all": pd.read_csv(T.RUNS / f"{m}_h0.5.csv")}
        for c, fn in conds.items():
            tag = f"{m}_h0.5_{c}"
            o = run(model=m, h=0.5, tag=tag, prep_d=fn)
            evals[c] = o if o is not None else pd.read_csv(RUNS / f"{tag}.csv")
        for c, o in evals.items():
            o = o.set_index("attempt_id"); z = o.join(G[["label"]], how="inner")
            r_all = auc_ci((z.label == "success").astype(int), z.p, z.group)
            zr = z[z.label.isin(["success", "fail"])]; r_real = auc_ci((zr.label == "success").astype(int), zr.p, zr.group)
            n_tr = int(o.index.isin(G.index).sum()) if "gold" in c else len(o)
            rows.append(dict(model=m, condition=c, n_train_pool=n_tr, auroc_vs_auto=roc_auc_score(o.y, o.p),
                             gold_all=r_all["auroc"], gold_all_lo=r_all["lo"], gold_all_hi=r_all["hi"],
                             gold_real=r_real["auroc"], gold_real_lo=r_real["lo"], gold_real_hi=r_real["hi"]))
    save(pd.DataFrame(rows), "a5_label_quality")


# ------------------------------------------------------------------ A6 occlusion saliency
def a6(n_mean=120, patch=32, stride=16):
    import torch
    import grip_video as gv
    from features import pad_resize
    from transformers import AutoModel
    dev = "cuda"
    d = T.load_labels(); folds = T.get_folds(d); F = T.Feats(0.5, 8, "dino")
    keep = []; a = T.ns(model="tmv", h=0.5, seeds=1, keep_models=keep)
    preds, _ = T.run_tmv(a, d, F, folds); p = preds[0]
    models = {k["fold"]: k for k in keep}
    dino = AutoModel.from_pretrained("facebook/dinov2-base").eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    def enc(imgs):  # (B,224,224,3) uint8 -> (B,1536)
        t = torch.tensor(imgs, device=dev).permute(0, 3, 1, 2).float() / 255; t = (t - mean) / std; out = []
        for b in range(0, len(t), 64):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                h = dino(pixel_values=t[b:b + 64]).last_hidden_state
            out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float())
        return torch.cat(out).cpu()
    att = pd.read_csv(ANN / "alkatt_attempts.csv").set_index("attempt_id"); fi = np.load(T.FEAT / "frame_idx.npy")
    m_last = F.ms[0]                                  # step index of t_p (newest frame)
    pos = [(y0, x0) for y0 in range(0, 224 - patch + 1, stride) for x0 in range(0, 224 - patch + 1, stride)]
    nG = int(np.sqrt(len(pos)))
    def saliency(i):
        r = d.iloc[i]; k = models[folds[i]]; net = k["net"].to(dev).eval(); row = int(r.row)
        a_ = att.loc[r.attempt_id]; fr = gv.frames(a_.set, "camera3", int(a_.episode_index), [int(fi[row, m_last])])
        img = pad_resize(next(iter(fr.values())))
        occ = [img]
        for (y0, x0) in pos:
            im = img.copy(); im[y0:y0 + patch, x0:x0 + patch] = 124; occ.append(im)
        e = enc(np.stack(occ))                                                     # (1+P, 1536)
        base_img = torch.tensor(F.img[row][None]).repeat(len(e), 1, 1, 1)          # (1+P, 3, W, D)
        cos = torch.nn.functional.cosine_similarity(e[0], base_img[0, 2, -1], dim=0).item()
        base_img[:, 2, -1] = e
        prop = torch.tensor(np.concatenate([F.state[row], F.action[row]], 1))[None].repeat(len(e), 1, 1)
        val = torch.tensor(F.valid[row])[None].repeat(len(e), 1)
        with torch.no_grad():
            z = net(((base_img - k["mu_i"]) / k["sd_i"]).to(dev), ((prop - k["mu_p"]) / k["sd_p"]).to(dev), val.to(dev)).cpu().numpy()
        return (z[0] - z[1:]).reshape(nG, nG), z[0], cos, img
    rng = np.random.default_rng(SEED); idx = rng.choice(len(d), n_mean, replace=False)
    maps, coss, imgs = [], [], {}
    for n, i in enumerate(idx):
        s, z0, c, im = saliency(i); maps.append(s); coss.append(c)
    yb = d.y.values; pb = p >= 0.5
    cases = {}
    for name, sel in [("TP", (yb == 1) & pb), ("TN", (yb == 0) & ~pb), ("FP", (yb == 0) & pb), ("FN", (yb == 1) & ~pb)]:
        cand = np.where(sel)[0]; order = cand[np.argsort(-np.abs(p[cand] - 0.5))][:2]
        for j, i in enumerate(order):
            s, z0, c, im = saliency(i); cases[f"{name}{j}"] = dict(attempt_id=d.attempt_id.iloc[i], p=float(p[i]), y=int(yb[i]), map=s, img=im)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "a6_saliency.npz", mean_map=np.mean(maps, 0), mean_abs_map=np.mean(np.abs(maps), 0),
                        idx=idx, **{f"case_{k}_map": v["map"] for k, v in cases.items()}, **{f"case_{k}_img": v["img"] for k, v in cases.items()})
    meta = dict(n_mean=n_mean, patch=patch, stride=stride, grid=nG, reencode_cosine_min=float(np.min(coss)), reencode_cosine_mean=float(np.mean(coss)),
                cases={k: dict(attempt_id=v["attempt_id"], p=v["p"], y=v["y"]) for k, v in cases.items()},
                seed0_auroc=float(roc_auc_score(yb, p)))
    json.dump(meta, open(OUT / "a6_saliency.json", "w"), indent=1); print(json.dumps(meta, indent=1))


# ------------------------------------------------------------------ A7 utility
def a7():
    o = pd.read_csv(RUNS / "tmv_h0.5_cal.csv").set_index("attempt_id")
    tim = pd.read_csv(ANN / "timing_rule.csv").set_index("attempt_id")
    o["to_next_s"] = (tim.gap_s.reindex(o.index).replace(np.inf, np.nan) + 0.5)
    G = gold(); rows = []
    z = o.join(G[["label"]], how="inner"); z = z[z.label.isin(["success", "fail"])].assign(y=lambda x: (x.label == "success").astype(int))
    for subset, x in [("all_eligible", o), ("gold_real_attempts", z)]:
        for tau in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]:
            ab = x.p_cal < tau; f = x.y == 0; s = x.y == 1
            rows.append(dict(subset=subset, tau=tau, n=len(x), fails=int(f.sum()), held=int(s.sum()),
                             fails_caught=(ab & f).sum() / f.sum(), held_wrongly_aborted=(ab & s).sum() / s.sum(),
                             abort_precision=(ab & f).sum() / max(ab.sum(), 1), aborts=int(ab.sum()),
                             mean_s_to_next_close_caught=x.loc[ab & f, "to_next_s"].mean()))
    save(pd.DataFrame(rows), "a7_utility")


def main():
    cmd = sys.argv[1]; t = time.time()
    fns = dict(a1=a1, a2=a2, a3=a3, a4=a4, a5=a5, a6=a6, a7=a7)
    for k in (fns if cmd == "all" else [cmd]): print(f"===== {k}", flush=True); fns[k]()
    print(f"done {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
