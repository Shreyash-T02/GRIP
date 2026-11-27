"""GRIP final (round v2): grasp-outcome prediction from pre-close multi-view video + proprioception.

Target  "held" (labels_v2_auto.csv; success/fail only, 'uncertain' and mechanical excludes dropped).
Input   at prediction time t_p = t_close - h: the W frames t_p, t_p - 0.25 s, ... (features_v2: 3 cams x DINOv2 / ResNet18,
        measured joint state, commanded action). Strictly causal: asserted against features_v2/frame_idx.npy.
Folds   splits/folds_v2.csv, StratifiedGroupKFold(5) over cube-position groups, frozen by `folds`.
Models  constant | logreg_mid / mlp_mid (midterm recipe: camera2 ResNet18 last frame, PCA, + state + window actions)
        | logreg_mv (3-cam DINOv2 last frame, PCA per cam, + state + actions) | tmv (temporal multi-view transformer)

  python -I pipeline/train_v2.py folds
  python -I pipeline/train_v2.py run --model tmv --h 0.5 [--cams 0,1,2] [--enc dino|resnet] [--W 8] [--no-img]
                                     [--no-prop] [--frac 1.0] [--shuffle-labels] [--seeds 3] [--tag NAME]
  python -I pipeline/train_v2.py grid          # every pre-registered run in splits/protocol_v2.json (skips done runs)
  python -I pipeline/train_v2.py metrics       # results/v2/metrics.csv, paired.csv, gold.csv (group bootstrap CIs)
  python -I pipeline/train_v2.py check         # smoke test on random labels (pipeline + leakage sanity)
"""
import argparse, hashlib, json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, brier_score_loss
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
ROOT = Path.home() / "grip"; ANN = ROOT / "annotations"; FEAT = ROOT / "features_v2"; SPL = ROOT / "splits"
RES = ROOT / "results" / "v2"; RUNS = RES / "runs"
SEED, K, FPS, STEP = 4672, 5, 30, 0.25
C_GRID = [0.001, 0.01, 0.1, 1.0]
MLP_GRID = [(64, a, it) for a in (1e-3, 1e-2, 1e-1) for it in (100, 300)]
TMV = dict(d=128, layers=2, heads=4, dropout=0.2, tok_drop=0.1, lr=3e-4, wd=0.05, bs=64, max_ep=80, patience=12)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now(): return time.strftime("%Y-%m-%d %H:%M:%S %Z")


# ------------------------------------------------------------------ data
LABEL_FILES = {"auto": "labels_v2_auto.csv", "gripper": "gripper_rule.csv", "vision": "vision_rule.csv"}


def load_labels(shuffle=False, source="auto"):
    """source='gripper'/'vision': EXPLORATORY label-source ablation (one annotator's votes as labels, eligible only)."""
    idx = pd.read_csv(FEAT / "index.csv")
    lab = pd.read_csv(ANN / LABEL_FILES[source]).rename(columns={"rule": "label"})[["attempt_id", "label"]]
    if source != "auto":
        elig = pd.read_csv(ANN / "labels_v2_auto.csv"); elig = elig[elig.label != "exclude"].attempt_id
        lab = lab[lab.attempt_id.isin(elig)]
    d = idx.reset_index().rename(columns={"index": "row"}).merge(lab, on="attempt_id")
    d = d[d.label.isin(["success", "fail"])].reset_index(drop=True)
    d["y"] = (d.label == "success").astype(int)
    if shuffle:  # permutation control: shuffle labels across attempts (keeps class balance)
        d["y"] = np.random.default_rng(SEED).permutation(d.y.values)
    return d


class Feats:
    """Window of W frames ending at t_close - h. Returns per-sample arrays restricted to rows."""
    def __init__(self, h, W, enc="dino"):
        m0 = int(round(h / STEP)); self.ms = list(range(m0, m0 + W))       # m = steps before t_close (0 = t_close)
        assert self.ms[-1] < 16, "window exceeds extracted frames"
        img = np.load(FEAT / ("dino_b14.npy" if enc == "dino" else "resnet18.npy"), mmap_mode="r")
        fi = np.load(FEAT / "frame_idx.npy"); idx = pd.read_csv(FEAT / "index.csv")
        tp = idx.t_close.values - h * FPS
        assert (fi[:, self.ms] <= tp[:, None] + 0.5).all(), "CAUSALITY VIOLATION: frame after prediction time"
        # time order oldest -> newest
        order = self.ms[::-1]
        self.img = np.asarray(img[:, :, order], dtype=np.float32)            # (N, 3, W, D)
        self.state = np.load(FEAT / "state.npy")[:, order]                    # (N, W, 6)
        self.action = np.load(FEAT / "action.npy")[:, order]
        self.valid = np.load(FEAT / "valid.npy")[:, order]                    # (N, W)
        self.img[~np.broadcast_to(self.valid[:, None], self.img.shape[:3])] = 0
        self.state[~self.valid] = 0; self.action[~self.valid] = 0


# ------------------------------------------------------------------ folds
def cmd_folds(a):
    out = SPL / "folds_v2.csv"
    if out.exists() and not a.force: sys.exit(f"{out} exists (frozen); --force to overwrite")
    d = load_labels()
    sgk = StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=SEED)
    d["fold"] = -1
    for f, (_, te) in enumerate(sgk.split(d, d.y, d.group)): d.loc[te, "fold"] = f
    d[["attempt_id", "group", "y", "fold"]].to_csv(out, index=False)
    print(d.groupby("fold").agg(n=("y", "size"), pos=("y", "sum"), groups=("group", "nunique")))
    print("sha256", sha(out))


def get_folds(d, fold_seed=None):
    if fold_seed is not None:  # addendum: repeated CV with a different fold assignment (same procedure)
        out = np.full(len(d), -1)
        for k, (_, te) in enumerate(StratifiedGroupKFold(K, shuffle=True, random_state=fold_seed).split(d, d.y, d.group)): out[te] = k
        return out
    f = pd.read_csv(SPL / "folds_v2.csv")
    if set(f.attempt_id) == set(d.attempt_id):
        return d.attempt_id.map(f.set_index("attempt_id").fold).values
    # other label sources cover a different set of attempts: folds are group-based, so map group -> fold
    gf = f.groupby("group").fold.agg(lambda x: x.unique().tolist()); assert (gf.str.len() == 1).all()
    out = d.group.map(gf.str[0]); assert out.notna().all(), "group without a frozen fold"
    return out.values.astype(int)


# ------------------------------------------------------------------ addendum hooks (defaults = registered behaviour)
def train_targets(d):
    """Training labels / eligibility may differ from evaluation labels (addendum: noise, label source, subsets)."""
    ytr = d["y_train"].values if "y_train" in d else d.y.values
    ok = d["train_ok"].values.astype(bool) if "train_ok" in d else np.ones(len(d), bool)
    return ytr, ok


def eval_folds(a, folds):
    return getattr(a, "only_folds", None) or list(range(K))


# ------------------------------------------------------------------ sklearn models
def flat_feats(F, rows, cams, enc_pca, tr, te, use_img=True, use_prop=True):
    """Last-frame image features (PCA per cam, fit on train) + last-frame state + window actions."""
    parts_tr, parts_te = [], []
    if use_img:
        for c in cams:
            x = F.img[rows, c, -1]
            sc = StandardScaler().fit(x[tr]); p = min(enc_pca, len(tr) - 1)
            pca = PCA(p, random_state=0).fit(sc.transform(x[tr]))
            parts_tr.append(pca.transform(sc.transform(x[tr]))); parts_te.append(pca.transform(sc.transform(x[te])))
    if use_prop:
        x = np.concatenate([F.state[rows, -1], F.action[rows].reshape(len(rows), -1)], 1)
        parts_tr.append(x[tr]); parts_te.append(x[te])
    Xtr, Xte = np.concatenate(parts_tr, 1), np.concatenate(parts_te, 1)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


def make_sk(model, hp):
    if model.startswith("logreg"): return LogisticRegression(C=hp, class_weight="balanced", max_iter=5000)
    w, al, it = hp
    return MLPClassifier((w,), alpha=al, max_iter=it, random_state=0, tol=0.0, n_iter_no_change=10**6)


def run_sklearn(a, d, F, folds):
    rows = d.row.values; g = d.group.values; y, ok = train_targets(d)
    cams = [1] if a.model.endswith("_mid") else a.cams
    pca = 32 if a.model.endswith("_mid") else 32
    grid = C_GRID if a.model.startswith("logreg") else MLP_GRID
    p = np.full(len(d), np.nan); sel = []
    for f in eval_folds(a, folds):
        tr, te = np.where((folds != f) & ok)[0], np.where(folds == f)[0]
        inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(tr, y[tr], g[tr]))
        sc = {}
        for hp in grid:
            s = []
            for itr, iva in inner:
                Xa, Xb = flat_feats(F, rows, cams, pca, tr[itr], tr[iva], not a.no_img, not a.no_prop)
                s.append(roc_auc_score(y[tr][iva], make_sk(a.model, hp).fit(Xa, y[tr][itr]).predict_proba(Xb)[:, 1]))
            sc[hp] = float(np.mean(s))
        best = max(grid, key=lambda h: (sc[h], -grid.index(h)))
        Xa, Xb = flat_feats(F, rows, cams, pca, tr, te, not a.no_img, not a.no_prop)
        p[te] = make_sk(a.model, best).fit(Xa, y[tr]).predict_proba(Xb)[:, 1]
        sel.append(dict(fold=f, best=str(best), inner_auc=sc[best]))
    return {0: p}, sel


# ------------------------------------------------------------------ temporal multi-view transformer
def run_tmv(a, d, F, folds):
    import torch, torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = d.row.values; g = d.group.values; y, ok = train_targets(d); y = y.astype(np.float32)
    cams = a.cams; W = F.img.shape[2]; hp = TMV
    calibrate = getattr(a, "calibrate", False); keep = getattr(a, "keep_models", None)

    class Net(nn.Module):
        def __init__(s, Dimg):
            super().__init__(); D = hp["d"]
            s.img = nn.ModuleList([nn.Sequential(nn.LayerNorm(Dimg), nn.Linear(Dimg, D)) for _ in cams]) if not a.no_img else None
            s.prop = nn.Sequential(nn.LayerNorm(12), nn.Linear(12, D)) if not a.no_prop else None
            s.cam_e = nn.Parameter(torch.zeros(len(cams) + 1, D)); s.time_e = nn.Parameter(torch.zeros(W, D))
            s.cls = nn.Parameter(torch.zeros(1, 1, D))
            nn.init.normal_(s.cam_e, std=0.02); nn.init.normal_(s.time_e, std=0.02); nn.init.normal_(s.cls, std=0.02)
            L = nn.TransformerEncoderLayer(D, hp["heads"], 2 * D, hp["dropout"], batch_first=True, norm_first=True)
            s.enc = nn.TransformerEncoder(L, hp["layers"], enable_nested_tensor=False); s.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1))

        def forward(s, img, prop, valid):
            toks, masks = [], []
            if s.img is not None:
                for j in range(len(cams)):
                    toks.append(s.img[j](img[:, j]) + s.cam_e[j] + s.time_e); masks.append(valid)
            if s.prop is not None:
                toks.append(s.prop(prop) + s.cam_e[-1] + s.time_e); masks.append(valid)
            x = torch.cat(toks, 1); m = torch.cat(masks, 1)                  # m True = keep
            if s.training and hp["tok_drop"] > 0:
                m = m & (torch.rand_like(m, dtype=torch.float) > hp["tok_drop"])
            m[:, -1] = m[:, -1] | ~m.any(1)                                    # never mask everything
            x = torch.cat([s.cls.expand(len(x), -1, -1), x], 1)
            m = torch.cat([torch.ones(len(x), 1, dtype=torch.bool, device=x.device), m], 1)
            return s.head(s.enc(x, src_key_padding_mask=~m)[:, 0]).squeeze(-1)

    IMG = torch.tensor(F.img[rows][:, cams]); PROP = torch.tensor(np.concatenate([F.state[rows], F.action[rows]], 2))
    VAL = torch.tensor(F.valid[rows]); Y = torch.tensor(y)
    preds, sel = {}, []
    for seed in range(a.seeds):
        p = np.full(len(d), np.nan); pc = np.full(len(d), np.nan)
        for f in eval_folds(a, folds):
            tr, te = np.where((folds != f) & ok)[0], np.where(folds == f)[0]
            if a.frac < 1.0:   # learning curve: subsample whole groups of the training fold
                gs = np.unique(g[tr]); rng = np.random.default_rng(SEED + seed)
                keep_g = rng.choice(gs, max(2, int(round(a.frac * len(gs)))), replace=False); tr = tr[np.isin(g[tr], keep_g)]
            # inner early-stopping split: 1/5 of training groups
            itr, iva = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED + seed).split(tr, y[tr], g[tr]))
            itr, iva = tr[itr], tr[iva]
            # feature standardization from the inner-train set (valid frames only)
            vm = VAL[itr]
            mu_i = IMG[itr][vm.unsqueeze(1).expand(-1, len(cams), -1)].mean(0) if not a.no_img else 0
            sd_i = IMG[itr][vm.unsqueeze(1).expand(-1, len(cams), -1)].std(0) + 1e-4 if not a.no_img else 1
            mu_p = PROP[itr][vm].mean(0); sd_p = PROP[itr][vm].std(0) + 1e-4
            def batch(ix):
                return ((IMG[ix] - mu_i) / sd_i).to(dev), ((PROP[ix] - mu_p) / sd_p).to(dev), VAL[ix].to(dev)
            torch.manual_seed(SEED + 1000 * seed + f)
            net = Net(IMG.shape[-1]).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
            pw = torch.tensor((1 - y[itr].mean()) / max(y[itr].mean(), 1e-3), device=dev)
            lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
            best, best_state, bad = np.inf, None, 0
            for ep in range(hp["max_ep"]):
                net.train(); perm = np.random.default_rng(SEED + ep + 100 * seed).permutation(itr)
                for b in range(0, len(perm), hp["bs"]):
                    ix = perm[b:b + hp["bs"]]; xi, xp, xv = batch(ix)
                    loss = lossf(net(xi, xp, xv), Y[ix].to(dev)); opt.zero_grad(); loss.backward(); opt.step()
                net.eval()
                with torch.no_grad():
                    xi, xp, xv = batch(iva); vl = lossf(net(xi, xp, xv), Y[iva].to(dev)).item()
                if vl < best - 1e-4: best, bad, best_state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= hp["patience"]: break
            net.load_state_dict(best_state); net.eval()
            with torch.no_grad():
                xi, xp, xv = batch(te); zt = net(xi, xp, xv).cpu().numpy(); p[te] = 1 / (1 + np.exp(-zt))
                if calibrate:  # addendum: Platt scaling fit on the early-stopping split only
                    xi, xp, xv = batch(iva); zv = net(xi, xp, xv).cpu().numpy()
                    pl = LogisticRegression(C=1e4, max_iter=1000).fit(zv[:, None], y[iva].astype(int))
                    pc[te] = pl.predict_proba(zt[:, None])[:, 1]
            if keep is not None and seed == 0:
                keep.append(dict(fold=f, net=net.cpu(), mu_i=mu_i, sd_i=sd_i, mu_p=mu_p, sd_p=sd_p, cams=cams))
            sel.append(dict(seed=seed, fold=f, best_val_loss=best, epochs=ep + 1, n_train=len(itr)))
        preds[seed] = p
        if calibrate: preds[f"cal{seed}"] = pc
    return preds, sel


# ------------------------------------------------------------------ run / grid
def run_name(a):
    if a.tag: return a.tag
    s = f"{a.model}_h{a.h}"
    if a.model in ("tmv", "logreg_mv"):
        if a.cams != [0, 1, 2]: s += "_cams" + "".join(map(str, a.cams))
        if a.enc != "dino": s += "_" + a.enc
        if a.W != 8 and a.model == "tmv": s += f"_W{a.W}"
    if a.no_img: s += "_noimg"
    if a.no_prop: s += "_noprop"
    if a.frac < 1: s += f"_frac{a.frac}"
    if a.shuffle_labels: s += "_shuffled"
    if getattr(a, "labels", "auto") != "auto": s += f"_lab{a.labels}"
    return s


def cmd_run(a, out=RUNS):
    name = run_name(a); out.mkdir(parents=True, exist_ok=True)
    if (out / f"{name}.csv").exists() and not a.force: print("skip", name); return
    t = time.time(); d = load_labels(a.shuffle_labels, getattr(a, "labels", "auto"))
    if getattr(a, "prep_d", None): d = a.prep_d(d)                      # addendum: y_train / train_ok / subsets
    if getattr(a, "folds_fn", None): folds = a.folds_fn(d)              # addendum: custom train/test splits
    elif a.random_folds: folds = np.random.default_rng(0).integers(0, K, len(d))
    else: folds = get_folds(d, getattr(a, "fold_seed", None))
    enc = "resnet" if a.model.endswith("_mid") else a.enc
    F = Feats(a.h, a.W if a.model == "tmv" else 8, enc)
    if a.model == "constant":
        ytr, ok = train_targets(d)
        preds = {0: np.array([ytr[(folds != f) & ok].mean() for f in folds])}; sel = []
    elif a.model == "tmv": preds, sel = run_tmv(a, d, F, folds)
    else: preds, sel = run_sklearn(a, d, F, folds)
    o = d[["attempt_id", "group", "y"]].assign(fold=folds)
    for s, p in preds.items(): o[f"p{s}"] = p
    o["p"] = np.mean([preds[s] for s in preds if not str(s).startswith("cal")], 0)
    cal = [preds[s] for s in preds if str(s).startswith("cal")]
    if cal: o["p_cal"] = np.mean(cal, 0)
    o = o[o.p.notna()]
    o.to_csv(out / f"{name}.csv", index=False)
    args = {k: v for k, v in vars(a).items() if k not in ("func", "prep_d", "folds_fn", "keep_models")}
    meta = dict(name=name, written=now(), args=args, sel=sel,
                seconds=round(time.time() - t, 1), labels_sha256=sha(ANN / LABEL_FILES[getattr(a, "labels", "auto")]),
                script_sha256=sha(__file__), auc=float(roc_auc_score(o.y, o.p)) if o.y.nunique() > 1 else None)
    json.dump(meta, open(out / f"{name}.json", "w"), indent=1, default=str)
    print(f"{name}: AUROC {meta['auc']}  ({meta['seconds']}s)", flush=True)
    return o


def ns(**kw):
    base = dict(model="tmv", h=0.5, cams=[0, 1, 2], enc="dino", W=8, no_img=False, no_prop=False, frac=1.0,
                shuffle_labels=False, seeds=3, tag=None, force=False, random_folds=False, labels="auto")
    base.update(kw); return argparse.Namespace(**base)


def registered():
    P = json.load(open(SPL / "protocol_v2.json"))
    return [ns(**r) for r in P["runs"]]


def cmd_grid(a):
    for r in registered():
        r.force = False; cmd_run(r)


# ------------------------------------------------------------------ metrics
def metr(y, p):
    if len(set(y)) < 2: return dict(auroc=np.nan, auprc=np.nan, bacc=np.nan, brier=np.nan)
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p),
                bacc=balanced_accuracy_score(y, p >= thr(p, y)), brier=brier_score_loss(y, p))


def thr(p, y):  # fixed rule: threshold at the training prevalence quantile is not available OOF; use 0.5 on
    return 0.5   # class-weighted models. (constant has bacc 0.5 by construction.)


def boot(y, p, g, B=2000, q=None):
    """Group (cube position) cluster bootstrap. q: second prediction vector for paired AUROC difference."""
    rng = np.random.default_rng(SEED); gs = np.unique(g); ix = {k: np.where(g == k)[0] for k in gs}
    out = []
    for _ in range(B):
        s = np.concatenate([ix[k] for k in rng.choice(gs, len(gs))])
        if len(set(y[s])) < 2: continue
        out.append(roc_auc_score(y[s], p[s]) - (roc_auc_score(y[s], q[s]) if q is not None else 0))
    return np.percentile(out, [2.5, 97.5])


def cmd_metrics(a):
    gold = pd.read_csv(ANN / "gold_v2.csv")
    gold = gold[~((gold.label == "exclude") & (gold.reason == "truncated"))].set_index("attempt_id")
    rows, grows = [], []
    for f in sorted(RUNS.glob("*.csv")):
        o = pd.read_csv(f); m = metr(o.y.values, o.p.values); lo, hi = boot(o.y.values, o.p.values, o.group.values)
        seeds = [c for c in o.columns if c[1:].isdigit()]
        sd = np.std([roc_auc_score(o.y, o[c]) for c in seeds]) if len(seeds) > 1 else 0.0
        rows.append(dict(run=f.stem, n=len(o), pos=int(o.y.sum()), **m, auroc_lo=lo, auroc_hi=hi, auroc_seed_sd=sd))
        x = o.set_index("attempt_id").join(gold[["label", "gold_split"]], how="inner")
        for subset, sel in [("gold_all", x.label.notna()), ("gold_real_attempts", x.label.isin(["success", "fail"]))]:
            z = x[sel]; yh = (z.label == "success").astype(int).values
            grows.append(dict(run=f.stem, subset=subset, n=len(z), pos=int(yh.sum()), **metr(yh, z.p.values)))
    M = pd.DataFrame(rows).round(4); G = pd.DataFrame(grows).round(4)
    RES.mkdir(parents=True, exist_ok=True); M.to_csv(RES / "metrics.csv", index=False); G.to_csv(RES / "gold.csv", index=False)
    # paired AUROC differences vs references (pre-registered comparisons)
    P = json.load(open(SPL / "protocol_v2.json")); pr = []
    for A, Bn in P["paired"]:
        fa, fb = RUNS / f"{A}.csv", RUNS / f"{Bn}.csv"
        if not (fa.exists() and fb.exists()): continue
        oa, ob = pd.read_csv(fa), pd.read_csv(fb).set_index("attempt_id").loc[pd.read_csv(fa).attempt_id]
        lo, hi = boot(oa.y.values, oa.p.values, oa.group.values, q=ob.p.values)
        pr.append(dict(a=A, b=Bn, diff=roc_auc_score(oa.y, oa.p) - roc_auc_score(oa.y, ob.p), lo=lo, hi=hi))
    pd.DataFrame(pr).round(4).to_csv(RES / "paired.csv", index=False)
    pd.set_option("display.width", 220)
    print(M.to_string(index=False)); print(G.to_string(index=False)); print(pd.DataFrame(pr).round(4).to_string(index=False))


def cmd_check(a):
    """Smoke test on shuffled labels + random folds into a scratch dir: everything should be near chance."""
    out = RES / "check"
    for m in ["constant", "logreg_mid", "logreg_mv", "tmv"]:
        cmd_run(ns(model=m, shuffle_labels=True, seeds=1, force=True, tag=f"check_{m}"), out=out)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("folds"); f.add_argument("--force", action="store_true"); f.set_defaults(func=cmd_folds)
    r = sp.add_parser("run"); r.set_defaults(func=cmd_run)
    r.add_argument("--model", required=True, choices=["constant", "logreg_mid", "mlp_mid", "logreg_mv", "tmv"])
    r.add_argument("--h", type=float, default=0.5); r.add_argument("--cams", type=lambda s: [int(c) for c in s.split(",")], default=[0, 1, 2])
    r.add_argument("--enc", default="dino", choices=["dino", "resnet"]); r.add_argument("--W", type=int, default=8)
    r.add_argument("--no-img", action="store_true"); r.add_argument("--no-prop", action="store_true")
    r.add_argument("--frac", type=float, default=1.0); r.add_argument("--shuffle-labels", action="store_true")
    r.add_argument("--seeds", type=int, default=3); r.add_argument("--tag"); r.add_argument("--force", action="store_true")
    r.add_argument("--random-folds", action="store_true")
    r.add_argument("--labels", default="auto", choices=list(LABEL_FILES), help="training-label source (non-auto = exploratory)")
    sp.add_parser("grid").set_defaults(func=cmd_grid); sp.add_parser("metrics").set_defaults(func=cmd_metrics)
    sp.add_parser("check").set_defaults(func=cmd_check)
    a = ap.parse_args(); a.func(a)


if __name__ == "__main__":
    main()
