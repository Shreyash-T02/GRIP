"""Addendum 2 (splits/protocol_v2_addendum2.json): nested dev-set hyperparameter search for tmv.

  python -I pipeline/hparam_v2.py dev       # H1: dev AUROC for every config, inside each outer training fold
  python -I pipeline/hparam_v2.py nested    # H2: per-fold selection -> retrain -> outer test (run tmv_nested_h0.5)
  python -I pipeline/hparam_v2.py summary   # tables in results/v2/addendum2/

Outer test folds are never used by `dev`; `nested` reads only dev scores to pick a config.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import train_v2 as T

OUT = T.RES / "addendum2"; OUT.mkdir(parents=True, exist_ok=True)
P = json.load(open(T.SPL / "protocol_v2_addendum2.json"))
G = P["H1_dev_grid"]["grid"]
DEFAULT = dict(T.TMV)
KEYS = list(G)
CONFIGS = [dict(zip(KEYS, v)) for v in itertools.product(*[G[k] for k in KEYS])]


def cid(c): return "_".join(f"{k}{c[k]}" for k in KEYS)
def nparams(c): return c["d"] * c["d"] * c["layers"]


def load():
    d = T.load_labels(); folds = T.get_folds(d); F = T.Feats(0.5, 8, "dino")
    return d, folds, F


def cmd_dev(a):
    d, folds, F = load(); f_out = OUT / "dev_scores.csv"
    done = set(pd.read_csv(f_out).apply(lambda r: (r.outer, r.config), axis=1)) if f_out.exists() else set()
    import os
    outers = [int(x) for x in os.environ.get("GRIP_OUTER", "0,1,2,3,4").split(",")]
    for f in outers:
        sub = d[folds != f].reset_index(drop=True)           # outer-training rows only
        inner = np.full(len(sub), -1)
        for k, (_, te) in enumerate(StratifiedGroupKFold(3, shuffle=True, random_state=T.SEED).split(sub, sub.y, sub.group)):
            inner[te] = k
        for c in CONFIGS:
            if (f, cid(c)) in done: continue
            T.TMV = {**DEFAULT, **c}
            a2 = T.ns(seeds=1); a2.only_folds = [0, 1, 2]
            preds, sel = T.run_tmv(a2, sub, F, inner)
            auc = roc_auc_score(sub.y, preds[0])
            row = dict(outer=f, config=cid(c), **c, dev_auc=auc, n=len(sub),
                       epochs=float(np.mean([s["epochs"] for s in sel])))
            pd.DataFrame([row]).to_csv(f_out, mode="a", header=not f_out.exists(), index=False)
            print(f"outer {f} {cid(c)}: dev AUROC {auc:.4f}", flush=True)
    T.TMV = DEFAULT


def pick(df):
    best = df.dev_auc.max(); cand = df[df.dev_auc >= best - 0.001]
    dflt = cand[(cand.d == DEFAULT["d"]) & (cand.layers == DEFAULT["layers"]) & (cand.dropout == DEFAULT["dropout"]) & (cand.lr == DEFAULT["lr"])]
    if len(dflt): return dflt.iloc[0]
    cand = cand.assign(np_=cand.d ** 2 * cand.layers).sort_values(["np_", "lr"])
    return cand.iloc[0]


def cmd_nested(a):
    dev = pd.read_csv(OUT / "dev_scores.csv"); assert dev.groupby("outer").size().eq(len(CONFIGS)).all(), "dev grid incomplete"
    d, folds, F = load(); p = np.full((3, len(d)), np.nan); chosen = []
    for f in range(T.K):
        b = pick(dev[dev.outer == f]); c = {k: (int(b[k]) if k in ("d", "layers") else float(b[k])) for k in KEYS}
        chosen.append(dict(outer=f, config=cid(c), dev_auc=float(b.dev_auc)))
        T.TMV = {**DEFAULT, **c}
        a2 = T.ns(seeds=3); a2.only_folds = [f]
        preds, _ = T.run_tmv(a2, d, F, folds)
        for s in range(3): p[s, folds == f] = preds[s][folds == f]
        print(f"outer {f}: {cid(c)} (dev {b.dev_auc:.4f})", flush=True)
    T.TMV = DEFAULT
    o = d[["attempt_id", "group", "y"]].assign(fold=folds)
    for s in range(3): o[f"p{s}"] = p[s]
    o["p"] = p.mean(0)
    o.to_csv(T.RUNS / "tmv_nested_h0.5.csv", index=False)
    json.dump(dict(name="tmv_nested_h0.5", written=T.now(), chosen=chosen, protocol="protocol_v2_addendum2.json",
                   script_sha256=T.sha(__file__), auc=float(roc_auc_score(o.y, o.p))),
              open(T.RUNS / "tmv_nested_h0.5.json", "w"), indent=1)
    print("tmv_nested_h0.5 AUROC", roc_auc_score(o.y, o.p))


def cmd_summary(a):
    dev = pd.read_csv(OUT / "dev_scores.csv")
    t = dev.groupby(KEYS).dev_auc.agg(["mean", "std", "min"]).reset_index().sort_values("mean", ascending=False)
    t.to_csv(OUT / "dev_table.csv", index=False)
    marg = pd.concat([dev.groupby(k).dev_auc.mean().rename("dev_auc").reset_index().rename(columns={k: "value"}).assign(param=k)
                      for k in KEYS])[["param", "value", "dev_auc"]]
    marg.to_csv(OUT / "dev_marginals.csv", index=False)
    print(t.head(10).to_string(index=False)); print(marg.to_string(index=False))
    dflt = t[(t.d == DEFAULT["d"]) & (t.layers == DEFAULT["layers"]) & (t.dropout == DEFAULT["dropout"]) & (t.lr == DEFAULT["lr"])]
    print("default rank", int(np.where(t.index == dflt.index[0])[0][0]) + 1, "of", len(t), "mean dev", float(dflt["mean"].iloc[0]))
    r = T.RUNS / "tmv_nested_h0.5.csv"
    if r.exists():
        n = pd.read_csv(r); base = pd.read_csv(T.RUNS / "tmv_h0.5.csv").set_index("attempt_id").loc[n.attempt_id]
        y, g = n.y.values, n.group.values; pa, pb = n.p.values, base.p.values
        rng = np.random.default_rng(T.SEED); ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}
        A, B, D = [], [], []
        for _ in range(2000):
            s = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
            if y[s].min() == y[s].max(): continue
            A.append(roc_auc_score(y[s], pa[s])); B.append(roc_auc_score(y[s], pb[s])); D.append(A[-1] - B[-1])
        res = dict(nested_auc=roc_auc_score(y, pa), nested_ci=np.percentile(A, [2.5, 97.5]).tolist(),
                   fixed_auc=roc_auc_score(y, pb), diff=roc_auc_score(y, pa) - roc_auc_score(y, pb),
                   diff_ci=np.percentile(D, [2.5, 97.5]).tolist(),
                   chosen=json.load(open(T.RUNS / "tmv_nested_h0.5.json"))["chosen"])
        json.dump(res, open(OUT / "nested_summary.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"dev": cmd_dev, "nested": cmd_nested, "summary": cmd_summary}.get(cmd, lambda a: sys.exit(__doc__))(None)
