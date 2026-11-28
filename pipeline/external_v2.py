"""A3: run the FROZEN v2 pipeline on untouched external sets (splits/protocol_v2_external.json).

Driven by repro/external.sh; the steps that use the frozen label scripts run with HOME=<work dir>, so that
~/grip there is an isolated tree (pipeline/ = symlink to this repo's code, datasets = symlinks, fresh annotations/).

  python pipeline/external_v2.py prepare WORK      # (real HOME) build WORK/grip; hash-check the frozen files
  python pipeline/external_v2.py segment           # (HOME=WORK) attempts of the external sets -> annotations/alkatt_attempts.csv
  python pipeline/external_v2.py predict WORK      # (real HOME) registered runs: train on ALL original data, predict external
  python pipeline/external_v2.py metrics WORK      # (real HOME) AUROC + cluster bootstrap CIs -> results/v2/external/

Segmentation reuses segment_alkatt.segment_episode() and its parameters P unchanged. Cluster for CIs and the
'group' column = <set>_b<block of 10 episodes>. Training never sees an external row (train_ok=False; the external
rows are fold 5, the only fold evaluated).
"""
import glob, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; REPO = HERE.parent
PROTO = REPO / "splits" / "protocol_v2_external.json"
OUT = REPO / "results" / "v2" / "external"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sets():
    P = json.loads(PROTO.read_text())
    return {s["short"]: f"{s['short']}@{s['revision'][:8]}" for s in P["data"]["E1"]}, P


# ------------------------------------------------------------------ prepare (real HOME)
def cmd_prepare(work):
    W = Path(work) / "grip"; (W / "datasets").mkdir(parents=True, exist_ok=True)
    for d in ("annotations", "splits", "results"): (W / d).mkdir(exist_ok=True)
    if not (W / "pipeline").exists(): (W / "pipeline").symlink_to(REPO / "pipeline")
    dirs, P = sets()
    for k, folder in dirs.items():
        src = REPO / "datasets" / folder
        assert (src / "meta" / "info.json").exists(), f"{src} missing: download first"
        if not (W / "datasets" / folder).exists(): (W / "datasets" / folder).symlink_to(src)
    (W / "datasets" / "extra_dirs.json").write_text(json.dumps(dirs))
    lf = W / "annotations" / "labels_final.csv"             # midterm human labels: none exist for external sets. gripper_rule.py's
    if not lf.exists(): lf.write_text("attempt_id,label\n")  # last step compares against them; empty file = empty comparison
    fr = json.loads((REPO / "splits" / "labels_v2_freeze.json").read_text())["sha256"]
    bad = [f for f, h in fr.items() if f.startswith("pipeline/") and sha(REPO / f) != h]
    assert not bad, f"frozen files changed: {bad}"
    print(f"prepared {W}: sets {dirs}; frozen label scripts match labels_v2_freeze.json ({sum(f.startswith('pipeline/') for f in fr)} files)")


# ------------------------------------------------------------------ segment (HOME=WORK)
def cmd_segment():
    sys.path.insert(0, str(HERE))
    import segment_alkatt as SA, grip_video as gv
    ROOT = Path.home() / "grip"; p = SA.P; fps = p["fps"]
    dirs, _ = sets(); rows, thr = [], {}
    for short, folder in dirs.items():
        files = sorted(glob.glob(str(ROOT / "datasets" / folder / "data/chunk-*/*.parquet")))
        d = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "index", "timestamp", "action", "observation.state"])
                       for f in files]).sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
        A = np.stack(d.action.values); S = np.stack(d["observation.state"].values)
        cl, op = np.percentile(A[:, 5], 5), np.percentile(A[:, 5], 95)
        lo, hi = cl + p["hyst_lo_frac"] * (op - cl), cl + p["hyst_hi_frac"] * (op - cl)
        thr[short] = dict(closed_level=round(float(cl), 3), open_level=round(float(op), 3), T_lo=round(float(lo), 3), T_hi=round(float(hi), 3))
        e_meta = gv.episodes(short)
        for e, idx in d.groupby("episode_index").indices.items():
            a, n = A[idx, 5], len(idx)
            mism = any(abs((e_meta.loc[e, f"videos/observation.images.{c}/to_timestamp"] - e_meta.loc[e, f"videos/observation.images.{c}/from_timestamp"]) * fps - n) >= 1.01
                       for c in gv.CAMS)
            for k, at in enumerate(SA.segment_episode(a, S[idx, 5], lo, hi, p)):
                tc = at["t_close"]; t0n = tc - int(round(p["t0_offset_s"] * fps)); t0 = max(t0n, at["open_start"], 0)
                win_end = tc + int(round(p["outcome_window_s"] * fps)); blk = int(e) // p["block_size"]
                rows.append(dict(attempt_id=f"{short}_e{e:03d}_a{k}", set=short, revision=folder.split("@")[1], family="X",
                                 episode_index=int(e), block=blk, attempt_k=k, ep_len=n, open_start=at["open_start"],
                                 close_cross=at["close_cross"], t_close=tc, t0=t0, act_end=min(tc + int(round(p["delta_s"] * fps)), n - 1),
                                 outcome_end=min(win_end, n - 1), t0_clamped=bool(t0 > t0n), window_truncated=bool(win_end > n - 1),
                                 settle_fallback=at["settle_fallback"], group=f"{short}_b{blk:02d}", video_mismatch=bool(mism)))
    att = pd.DataFrame(rows)
    att["n_attempts_in_ep"] = att.groupby(["set", "episode_index"]).attempt_id.transform("size")
    (ROOT / "annotations").mkdir(exist_ok=True); att.to_csv(ROOT / "annotations" / "alkatt_attempts.csv", index=False)
    json.dump(dict(params=p, thresholds=thr, segment_alkatt_sha256=sha(HERE / "segment_alkatt.py")),
              open(ROOT / "splits" / "external_segmentation.json", "w"), indent=1)
    print(att.groupby("set").agg(episodes=("episode_index", "nunique"), attempts=("attempt_id", "size"),
                                 truncated=("window_truncated", "sum"), video_mismatch=("video_mismatch", "sum")).to_string())
    print("thresholds:", json.dumps(thr))


# ------------------------------------------------------------------ predict (real HOME)
def combined(T, work, h, W, enc):
    """Original eligible attempts (train) + external eligible attempts (test, fold 5), features side by side."""
    d0 = T.load_labels(); f0 = T.get_folds(d0)
    EXT = Path(work) / "grip"
    idx = pd.read_csv(EXT / "features_v2" / "index.csv"); lab = pd.read_csv(EXT / "annotations" / "labels_v2_auto.csv")
    att = pd.read_csv(EXT / "annotations" / "alkatt_attempts.csv")[["attempt_id", "group"]]
    d1 = idx.reset_index().rename(columns={"index": "row"}).drop(columns=["group"], errors="ignore").merge(att, on="attempt_id")
    d1 = d1.merge(lab[["attempt_id", "label"]], on="attempt_id"); d1 = d1[d1.label.isin(["success", "fail"])].reset_index(drop=True)
    d1["y"] = (d1.label == "success").astype(int)
    feat0 = T.FEAT
    F0 = T.Feats(h, W, enc)
    T.FEAT = EXT / "features_v2"; F1 = T.Feats(h, W, enc); T.FEAT = feat0
    n0 = F0.img.shape[0]; d1["row"] = d1.row + n0
    for k in ("img", "state", "action", "valid"): setattr(F0, k, np.concatenate([getattr(F0, k), getattr(F1, k)]))
    d = pd.concat([d0.assign(train_ok=True), d1.assign(train_ok=False)], ignore_index=True)
    folds = np.r_[f0, np.full(len(d1), 5)]
    return d, F0, folds


def cmd_predict(work):
    sys.path.insert(0, str(HERE)); import train_v2 as T
    _, P = sets(); out = OUT / "runs"; out.mkdir(parents=True, exist_ok=True)
    for r in P["runs"]:
        a = T.ns(model=r["model"], h=r["h"], cams=r.get("cams", [0, 1, 2]), only_folds=[5]); name = T.run_name(a)
        if (out / f"{name}.csv").exists(): print("skip", name); continue
        t = time.time(); enc = "resnet" if a.model.endswith("_mid") else a.enc
        d, F, folds = combined(T, work, a.h, a.W if a.model == "tmv" else 8, enc)
        if a.model == "constant":
            ytr, ok = T.train_targets(d); preds = {0: np.where(folds == 5, ytr[(folds != 5) & ok].mean(), np.nan)}; sel = []
        elif a.model == "tmv": preds, sel = T.run_tmv(a, d, F, folds)
        else: preds, sel = T.run_sklearn(a, d, F, folds)
        o = d[["attempt_id", "group", "y"]].assign(fold=folds)
        for s, p in preds.items(): o[f"p{s}"] = p
        o["p"] = np.mean([preds[s] for s in preds if not str(s).startswith("cal")], 0); o = o[folds == 5]
        o.to_csv(out / f"{name}.csv", index=False)
        from sklearn.metrics import roc_auc_score
        meta = dict(name=name, written=T.now(), run=r, sel=sel, seconds=round(time.time() - t, 1), n_train=int((folds != 5).sum()),
                    n_test=int(len(o)), train_v2_sha256=sha(HERE / "train_v2.py"), auc=float(roc_auc_score(o.y, o.p)) if o.y.nunique() > 1 else None)
        json.dump(meta, open(out / f"{name}.json", "w"), indent=1, default=str)
        print(f"{name}: external AUROC {meta['auc']}  (train {meta['n_train']}, test {meta['n_test']}, {meta['seconds']}s)", flush=True)


# ------------------------------------------------------------------ metrics (real HOME)
def cmd_metrics(work):
    """Same metric code as the study (train_v2.metr / boot): AUROC, 95% cluster-bootstrap CI over (set, block), B=2000."""
    sys.path.insert(0, str(HERE)); import train_v2 as T
    _, P = sets(); runs = {}
    for r in P["runs"]:
        name = T.run_name(T.ns(model=r["model"], h=r["h"], cams=r.get("cams", [0, 1, 2])))
        runs[name] = pd.read_csv(OUT / "runs" / f"{name}.csv"); runs[name]["set"] = runs[name].attempt_id.str.split("_").str[0]

    def ece(y, p, b=10):
        e = np.minimum((p * b).astype(int), b - 1)
        return float(sum(abs(y[e == k].mean() - p[e == k].mean()) * (e == k).mean() for k in range(b) if (e == k).any()))
    rows = []
    for name, o in runs.items():
        for sub, g in [("E1 all", o)] + list(o.groupby("set")):
            y, p, grp = g.y.values, g.p.values, g.group.values
            m = T.metr(y, p); lo, hi = T.boot(y, p, grp) if len(set(y)) > 1 else (np.nan, np.nan)
            rows.append(dict(run=name, subset=sub, n=len(g), held=int(y.sum()), clusters=len(set(grp)), auroc=m["auroc"], ci_lo=lo, ci_hi=hi,
                             auprc=m["auprc"], bacc=m["bacc"], brier=m["brier"], ece=ece(y, p)))
    M = pd.DataFrame(rows); M.to_csv(OUT / "metrics_external.csv", index=False); print(M.round(3).to_string(index=False))
    pr = []
    for a_, b_ in [("tmv_h0.5", "logreg_mid_h0.5"), ("tmv_h0.5", "logreg_mv_h0.5"), ("tmv_h0.5", "tmv_h0.5_cams2")]:
        if a_ in runs and b_ in runs:
            m = runs[a_].merge(runs[b_], on=["attempt_id", "group", "y"], suffixes=("_a", "_b"))
            d0 = T.metr(m.y.values, m.p_a.values)["auroc"] - T.metr(m.y.values, m.p_b.values)["auroc"]
            lo, hi = T.boot(m.y.values, m.p_a.values, m.group.values, q=m.p_b.values)
            pr.append(dict(a=a_, b=b_, n=len(m), diff=d0, ci_lo=lo, ci_hi=hi))
    P2 = pd.DataFrame(pr); P2.to_csv(OUT / "paired_external.csv", index=False); print("\n" + P2.round(3).to_string(index=False))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "prepare": cmd_prepare(sys.argv[2])
    elif c == "segment": cmd_segment()
    elif c == "predict": cmd_predict(sys.argv[2])
    elif c == "metrics": cmd_metrics(sys.argv[2])
    else: sys.exit(__doc__)
