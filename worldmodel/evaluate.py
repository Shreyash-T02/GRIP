"""Part B W3: outcome evaluators on world-model features (splits/protocol_wm.json "models", "training", "primary").

Inputs (worldmodel/wm_features.py): direct = DINOv2 of the top/side frame at t_p (2 x 1536) + joint state at t_p (6)
+ the 6 proposed actions (36); imagined = DINOv2 of the 10 imagined frames, both cams (K samples per close).

  M0  majority class (training-fold prevalence)
  M1  direct -> MLP (hidden 128)
  M2  direct + mean over frames and K of imagined DINOv2 -> MLP (hidden 128)
  M3  direct -> MLP branch; imagined sequence -> linear + GRU (128); concatenated -> linear head.
      Trained on a random one of the K samples per example and epoch; prediction = mean probability over K.
  M4  M1 widened to M3's parameter count (capacity-matched direct)
  C1  M3 on the REAL future frames (K = 1; only closes whose episode covers the 10 future frames)
  C2 / C2b  M3 on imagination from zero / shuffled actions;  CS = M3 with shuffled labels (control)

Training (fixed, not tuned on test folds): 5 frozen grouped folds (splits/folds_v2.csv); in each, an inner
early-stopping split of 1/5 of the training groups (StratifiedGroupKFold, seed 467, same for all seeds and models);
standardisation fit on the inner-train part; AdamW, class-weighted BCE, early stopping on inner-val BCE; 3 seeds,
probabilities averaged. Decision threshold per fold = the one maximising balanced accuracy on the inner-val
predictions (chosen on training folds only).

  python evaluate.py run --model M3 --imag ft_real           (writes results/wm/w3/runs/<name>.csv)
  python evaluate.py metrics                                  (AUROC + cluster-bootstrap CIs, paired tests)
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import guard  # noqa: E402

SEED = 467; K_FOLDS = 5; N_SEEDS = 3
HP = dict(h=128, dropout=0.3, lr=1e-3, wd=1e-2, bs=64, max_ep=200, patience=20)
FEAT = HERE / "cache/feat"; OUT = ROOT / "results/wm/w3"


# ------------------------------------------------------------------ data
def load_targets():
    """Eligible closes with frozen labels and folds (same as Part A: success/fail; uncertain dropped)."""
    idx = pd.read_csv(ROOT / "features_v2/index.csv")[["attempt_id", "set", "group"]]
    lab = pd.read_csv(ROOT / "annotations/labels_v2_auto.csv")[["attempt_id", "label"]]
    f = pd.read_csv(ROOT / "splits/folds_v2.csv")[["attempt_id", "fold", "y"]]
    d = idx.merge(lab, on="attempt_id").merge(f, on="attempt_id")
    d = d[d.label.isin(["success", "fail"])].reset_index(drop=True)
    assert ((d.label == "success").astype(int) == d.y).all(), "labels disagree with the frozen folds"
    return d


def align(ids, z_ids):
    pos = {a: i for i, a in enumerate(z_ids)}
    return np.array([pos[a] for a in ids])


def direct_inputs(R, ix):
    return np.concatenate([R["dino_tp"][ix].reshape(len(ix), -1).astype(np.float32), R["state_tp"][ix],
                           R["prop_actions"][ix].reshape(len(ix), -1)], 1)


def seq_inputs(Z, ix):                                # (N, K, 2, G, D) -> (N, K, G, 2*D)
    x = Z[ix].astype(np.float32)
    return np.transpose(x, (0, 1, 3, 2, 4)).reshape(x.shape[0], x.shape[1], x.shape[3], -1)


# ------------------------------------------------------------------ models
def build_net(kind, d_dir, d_seq, width=None):
    import torch.nn as nn, torch
    h, p = HP["h"], HP["dropout"]

    class Direct(nn.Module):
        def __init__(s, w): super().__init__(); s.f = nn.Sequential(nn.Linear(d_dir, w), nn.GELU(), nn.Dropout(p), nn.Linear(w, 1))
        def forward(s, xd, xs=None): return s.f(xd).squeeze(-1)

    class Seq(nn.Module):
        def __init__(s):
            super().__init__()
            s.d = nn.Sequential(nn.Linear(d_dir, h), nn.GELU(), nn.Dropout(p))
            s.e = nn.Sequential(nn.Linear(d_seq, h), nn.GELU(), nn.Dropout(p)); s.g = nn.GRU(h, h, batch_first=True)
            s.head = nn.Sequential(nn.Dropout(p), nn.Linear(2 * h, 1))
        def forward(s, xd, xs):
            _, hs = s.g(s.e(xs)); return s.head(torch.cat([s.d(xd), hs[-1]], 1)).squeeze(-1)

    if kind in ("M1", "M2"): return Direct(h)
    if kind == "M4": return Direct(width)
    return Seq()


def n_params(net): return sum(p.numel() for p in net.parameters())


def m4_width(d_dir, d_seq):
    target = n_params(build_net("M3", d_dir, d_seq)); return int(round((target - 1) / (d_dir + 2))), target


def fit_predict(kind, Xd, Xs, y, folds, groups, seeds=N_SEEDS, dev=None, log=None):
    """Out-of-fold probabilities. Xd (N, Dd); Xs (N, K, G, Ds) or None. Returns p (N,), p_seeds (S, N), thr (N,)."""
    import torch, torch.nn as nn
    from sklearn.model_selection import StratifiedGroupKFold
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    N = len(y); P = np.full((seeds, N), np.nan); thr = np.full(N, np.nan)
    if kind == "M0":
        for f in range(K_FOLDS):
            te = folds == f; P[:, te] = y[folds != f].mean()
        return P.mean(0), P, np.full(N, 0.5)
    width = m4_width(Xd.shape[1], Xs.shape[-1] if Xs is not None else 2 * 1536)[0] if kind == "M4" else None
    for f in range(K_FOLDS):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        a, b = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(tr, y[tr], groups[tr]))
        itr, iva = tr[a], tr[b]
        mu_d, sd_d = Xd[itr].mean(0), Xd[itr].std(0) + 1e-4
        Td = torch.tensor((Xd - mu_d) / sd_d, dtype=torch.float32)
        if Xs is not None:
            mu_s, sd_s = Xs[itr].reshape(-1, Xs.shape[-1]).mean(0), Xs[itr].reshape(-1, Xs.shape[-1]).std(0) + 1e-4
            Ts = torch.tensor((Xs - mu_s) / sd_s, dtype=torch.float32)                  # (N, K, G, Ds)
        Y = torch.tensor(y, dtype=torch.float32); K = Ts.shape[1] if Xs is not None else 1
        val_p = np.zeros((seeds, len(iva)))
        for s in range(seeds):
            torch.manual_seed(SEED + 1000 * s + f); rng = np.random.default_rng(SEED + 1000 * s + f)
            net = build_net(kind, Xd.shape[1], Xs.shape[-1] if Xs is not None else 0, width).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
            pw = torch.tensor((1 - y[itr].mean()) / max(y[itr].mean(), 1e-3), device=dev)
            lossf = nn.BCEWithLogitsLoss(pos_weight=pw)

            def prob(ix):                         # mean probability over the K samples
                net.eval()
                with torch.no_grad():
                    xd = Td[ix].to(dev)
                    if Xs is None: return torch.sigmoid(net(xd)).cpu().numpy()
                    return np.mean([torch.sigmoid(net(xd, Ts[ix, k].to(dev))).cpu().numpy() for k in range(K)], 0)

            def vloss(ix):
                pv = np.clip(prob(ix), 1e-6, 1 - 1e-6); w = np.where(y[ix] == 1, pw.item(), 1.0)
                return float(np.mean(-w * (y[ix] * np.log(pv) + (1 - y[ix]) * np.log(1 - pv))))

            best, best_state, bad = np.inf, None, 0
            for ep in range(HP["max_ep"]):
                net.train(); perm = rng.permutation(itr)
                for i in range(0, len(perm), HP["bs"]):
                    ix = perm[i: i + HP["bs"]]; xd = Td[ix].to(dev)
                    if Xs is None: z = net(xd)
                    else: z = net(xd, Ts[ix, rng.integers(0, K, len(ix))].to(dev))
                    loss = lossf(z, Y[ix].to(dev)); opt.zero_grad(); loss.backward(); opt.step()
                vl = vloss(iva)
                if vl < best - 1e-4: best, bad, best_state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= HP["patience"]: break
            net.load_state_dict(best_state)
            P[s, te] = prob(te); val_p[s] = prob(iva)
            if log is not None: log.append(dict(model=kind, fold=f, seed=s, best_val_bce=round(best, 4), epochs=ep + 1,
                                                 n_train=len(itr), params=n_params(net)))
        thr[te] = best_threshold(y[iva], val_p.mean(0))
    return P.mean(0), P, thr


def best_threshold(y, p):
    from sklearn.metrics import balanced_accuracy_score
    cands = np.unique(np.concatenate([[0.5], p]))
    sc = [balanced_accuracy_score(y, p >= c) for c in cands]
    return float(cands[int(np.argmax(sc))])


# ------------------------------------------------------------------ run
def cmd_run(a):
    d = load_targets()
    guard.require_registered(set(d.set), __file__, HERE / "wm_features.py", HERE / "imagine.py", HERE / "data.py")
    R = np.load(FEAT / "real.npz"); ix = align(d.attempt_id, R["attempt_id"])
    y = d.y.values.astype(float); folds = d.fold.values; groups = d.group.values
    if a.shuffle_labels: y = np.random.default_rng(SEED).permutation(y)
    keep = np.ones(len(d), bool); Xs = None
    Xd = direct_inputs(R, ix)
    if a.model == "C1":
        keep = R["fut_ok"][ix]; Xs = seq_inputs(R["fut_dino"][:, None], ix)            # K = 1, real future
    elif a.model in ("M2", "M3"):
        Z = np.load(FEAT / f"imag_{a.imag}.npz"); zi = align(d.attempt_id, Z["attempt_id"]); Xs = seq_inputs(Z["dino"], zi)
        if a.model == "M2": Xd = np.concatenate([Xd, Xs.mean((1, 2))], 1); Xs = None
    d, Xd, y, folds, groups = d[keep].reset_index(drop=True), Xd[keep], y[keep], folds[keep], groups[keep]
    Xs = Xs[keep] if Xs is not None else None
    log = []; t0 = time.time()
    p, P, thr = fit_predict(a.model, Xd, Xs, y, folds, groups, log=log)
    name = a.name or "_".join(x for x in [a.model, a.imag if a.model in ("M2", "M3") else "", "shuflab" if a.shuffle_labels else ""] if x)
    o = d[["attempt_id", "group", "fold"]].assign(y=y.astype(int), p=p, thr=thr, **{f"s{s}": P[s] for s in range(len(P))})
    (OUT / "runs").mkdir(parents=True, exist_ok=True); o.to_csv(OUT / "runs" / f"{name}.csv", index=False)
    json.dump(dict(name=name, model=a.model, imag=a.imag, shuffle_labels=a.shuffle_labels, n=len(o), hp=HP, seeds=N_SEEDS,
                   seconds=round(time.time() - t0, 1), log=log), open(OUT / "runs" / f"{name}.json", "w"), indent=1)
    from sklearn.metrics import roc_auc_score
    print(name, "n", len(o), "AUROC", round(roc_auc_score(o.y, o.p), 4), f"{time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ metrics
def boot(y, p, g, q=None, B=2000):
    """Cluster bootstrap over cube-position groups (as Part A train_v2.boot). q: paired AUROC difference."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(SEED); gs = np.unique(g); ix = {k: np.where(g == k)[0] for k in gs}; out = []
    for _ in range(B):
        s = np.concatenate([ix[k] for k in rng.choice(gs, len(gs))])
        if len(set(y[s])) < 2: continue
        out.append(roc_auc_score(y[s], p[s]) - (roc_auc_score(y[s], q[s]) if q is not None else 0))
    return np.percentile(out, [2.5, 97.5])


def metr(o):
    from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score, confusion_matrix
    y, p = o.y.values, o.p.values; yh = (p >= o.thr.values).astype(int); lo, hi = boot(y, p, o.group.values)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(n=len(o), pos=int(y.sum()), auroc=roc_auc_score(y, p), auroc_lo=lo, auroc_hi=hi, auprc=average_precision_score(y, p),
                bacc=balanced_accuracy_score(y, yh), f1_success=f1_score(y, yh), brier=brier_score_loss(y, p), tn=tn, fp=fp, fn=fn, tp=tp)


PAIRED = [("M3_ft_real", "M4", "PRIMARY"), ("M2_ft_real", "M1", "secondary"), ("M3_zs_real", "M4", "secondary"),
          ("M2_zs_real", "M1", "secondary"), ("C1", "M3_ft_real", "secondary"), ("C1", "M3_zs_real", "secondary"),
          ("C1", "M1", "secondary"), ("M3_ft_real", "M3_ft_zero", "secondary"), ("M3_ft_real", "M3_ft_shuffle", "secondary"),
          ("M3_zs_real", "M3_zs_zero", "secondary"), ("M3_zs_real", "M3_zs_shuffle", "secondary")]


def cmd_metrics(a):
    runs = {f.stem: pd.read_csv(f) for f in sorted((OUT / "runs").glob("*.csv"))}
    for ref, f in [("R1_partA_tmv_fixedcams", "tmv_h0.5_cams01"), ("R2_partA_tmv_allcams", "tmv_h0.5")]:
        p = ROOT / "results/v2/runs" / f"{f}.csv"
        if p.exists():
            o = pd.read_csv(p); o["thr"] = 0.5; runs[ref] = o
    gold = pd.read_csv(ROOT / "annotations/gold_v2.csv"); gold = gold[gold.label.isin(["success", "fail"])].set_index("attempt_id")
    rows, hum = [], []
    for k, o in runs.items():
        rows.append(dict(run=k, **metr(o)))
        h = o[o.attempt_id.isin(gold.index)].copy(); h["y"] = (gold.loc[h.attempt_id].label.values == "success").astype(int)
        if len(h) and h.y.nunique() == 2: hum.append(dict(run=k, **metr(h)))
    pr = []
    for A, B, role in PAIRED:
        if A not in runs or B not in runs: continue
        oa = runs[A]; ob = runs[B].set_index("attempt_id"); oa = oa[oa.attempt_id.isin(ob.index)]
        q = ob.loc[oa.attempt_id].p.values
        from sklearn.metrics import roc_auc_score
        lo, hi = boot(oa.y.values, oa.p.values, oa.group.values, q=q)
        pr.append(dict(a=A, b=B, role=role, n=len(oa), diff=roc_auc_score(oa.y, oa.p) - roc_auc_score(oa.y, q), lo=lo, hi=hi, excludes_0=bool(lo > 0 or hi < 0)))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, t in [("metrics", rows), ("human_subset", hum), ("paired", pr)]:
        pd.DataFrame(t).round(4).to_csv(OUT / f"{name}.csv", index=False)
        print(f"== {name}\n" + pd.DataFrame(t).round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "metrics"])
    ap.add_argument("--model", choices=["M0", "M1", "M2", "M3", "M4", "C1"]); ap.add_argument("--imag", default="")
    ap.add_argument("--shuffle_labels", action="store_true"); ap.add_argument("--name", default=None)
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_metrics(a)


if __name__ == "__main__":
    main()
