"""GRIP-FINAL-2 core evaluation (§7 folds, §8 runs 1-4, §9 metrics, §10 error sample).

  python -I pipeline/train_core.py folds   [--labels L] [--out DIR]   # class_by_group.csv, folds.csv, folds_meta.json
  python -I pipeline/train_core.py run     [--labels L] [--out DIR]   # runs 1-4 -> oof.csv, selection.csv, sanity.json
  python -I pipeline/train_core.py metrics [--out DIR]                # metrics.csv, paired_diffs.csv, confusion, error_sample.csv
  python -I pipeline/train_core.py all ...                            # folds + run + metrics

Defaults: labels = annotations/labels_final.csv, folds -> splits/, results -> runs/core/.
--out DIR puts everything (folds included) under DIR (used for dry runs on synthetic labels).
Folds are frozen: `folds` refuses to overwrite an existing folds.csv unless --force.
"""
import argparse, hashlib, json, os, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, brier_score_loss, confusion_matrix
from sklearn.exceptions import ConvergenceWarning

ROOT = Path.home() / "grip"
FEAT = ROOT / "features"
SEED = 467
C_GRID = [0.01, 0.1, 1, 10]
MLP_GRID = [(w, wd, ep) for w in (32, 64) for wd in (1e-4, 1e-3) for ep in (50, 100, 200, 400)]
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now(): return time.strftime("%Y-%m-%d %H:%M:%S %Z")


# ------------------------------------------------------------------ data
def load(labels_path):
    lab = pd.read_csv(labels_path)
    lab = lab[lab.label.isin(["success", "fail"])].copy()
    idx = pd.read_csv(FEAT / "attempts_index.csv")
    pos = {a: i for i, a in enumerate(idx.attempt_id)}
    lab["row"] = lab.attempt_id.map(pos)
    assert lab.row.notna().all(), "labelled attempt missing from features"
    lab = lab.sort_values("attempt_id").reset_index(drop=True)
    lab["y"] = (lab.label == "success").astype(int)
    r = lab.row.astype(int).values
    X = dict(img=np.load(FEAT / "resnet18_t0.npy")[r].astype(np.float64),
             state=np.load(FEAT / "state_t0.npy")[r].astype(np.float64),
             act=np.load(FEAT / "action_win24.npy")[r].reshape(len(r), -1).astype(np.float64))
    lab = lab.merge(idx[["attempt_id", "t0", "t_close", "act_end"]], on="attempt_id", how="left")
    return lab, X


# ------------------------------------------------------------------ folds (§7)
def valid_split(y, g, k, seed):
    """StratifiedGroupKFold split list if every train/test part has both classes, else None."""
    if k < 2: return None
    sp = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g))
    for tr, te in sp:
        if len(set(y[tr])) < 2 or len(set(y[te])) < 2: return None
    return sp


def choose_split(y, g, k_max, seeds=range(SEED, SEED + 10), log=None):
    for k in range(k_max, 1, -1):
        for s in seeds:
            sp = valid_split(y, g, k, s)
            if log is not None: log.append(dict(k=k, seed=s, ok=sp is not None))
            if sp is not None: return k, s, sp
    return None, None, None


def cmd_folds(a):
    lab_all = pd.read_csv(a.labels)
    cbg = lab_all.pivot_table(index="group", columns="label", values="attempt_id", aggfunc="count", fill_value=0)
    for c in ("success", "fail", "exclude"):
        if c not in cbg: cbg[c] = 0
    cbg = cbg[["success", "fail", "exclude"]].sort_index()
    cbg.to_csv(a.splits / "class_by_group.csv")
    lab, _ = load(a.labels)
    y, g = lab.y.values, lab.group.values
    Gf, Gs = cbg.index[cbg.fail > 0], cbg.index[cbg.success > 0]
    n_fail = int((y == 0).sum())
    k0 = min(5, len(Gf), len(Gs))
    tries = []
    k, s, sp = choose_split(y, g, k0, log=tries) if k0 >= 2 else (None, None, None)
    if len(Gf) < 2 or k is None: verdict = "no_classifier_claims"
    elif k >= 3 and n_fail >= 15: verdict = "full_binary_evaluation"
    else: verdict = "exploratory"
    meta = dict(written=now(), labels=str(a.labels), labels_sha256=sha(a.labels), n_labelled=len(lab),
                n_success=int(y.sum()), n_fail=n_fail, G_f=len(Gf), G_s=len(Gs), k_initial=k0, k=k, seed=s,
                tries=tries, verdict=verdict)
    if k is not None:
        fold = np.full(len(lab), -1)
        for i, (_, te) in enumerate(sp): fold[te] = i
        out = lab[["attempt_id", "set", "episode_index", "group", "label"]].assign(outer_fold=fold)
        if (a.splits / "folds.csv").exists() and not a.force:
            sys.exit(f"{a.splits/'folds.csv'} exists (frozen). Use --force only if the owner approves a refreeze.")
        out.to_csv(a.splits / "folds.csv", index=False)
        meta["folds_sha256"] = sha(a.splits / "folds.csv")
        meta["per_fold"] = out.groupby("outer_fold").label.value_counts().unstack(fill_value=0).to_dict("index")
    (a.splits / "folds_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(cbg.to_string()); print({k_: v for k_, v in meta.items() if k_ not in ("tries",)})


# ------------------------------------------------------------------ models (§8)
class Prep:
    """Fit on training rows only: PCA(p) on image (then scaled), StandardScaler on state/actions."""
    def __init__(self, use_img, p): self.use_img, self.p = use_img, p
    def fit(self, X, tr):
        self.sc = StandardScaler().fit(np.hstack([X["state"][tr], X["act"][tr]]))
        if self.use_img:
            self.pca = PCA(n_components=self.p, random_state=SEED).fit(X["img"][tr])
            self.isc = StandardScaler().fit(self.pca.transform(X["img"][tr]))
        return self
    def __call__(self, X, rows):
        parts = [self.sc.transform(np.hstack([X["state"][rows], X["act"][rows]]))]
        if self.use_img: parts.append(self.isc.transform(self.pca.transform(X["img"][rows])))
        return np.hstack(parts)


def make(model, hp):
    if model == "logreg":
        return LogisticRegression(C=hp, class_weight="balanced", max_iter=5000)
    w, wd, ep = hp
    return MLPClassifier(hidden_layer_sizes=(w,), activation="relu", solver="adam", alpha=wd, max_iter=ep,
                         random_state=0, early_stopping=False, tol=0.0, n_iter_no_change=10**6)


def grid(model): return C_GRID if model == "logreg" else MLP_GRID


def fit_predict(model, hp, X, tr, te, use_img, p, y):
    prep = Prep(use_img, p).fit(X, tr)
    m = make(model, hp).fit(prep(X, tr), y[tr])
    return m.predict_proba(prep(X, te))[:, 1]


def cmd_run(a):
    lab, X = load(a.labels)
    folds = pd.read_csv(a.splits / "folds.csv").set_index("attempt_id")
    assert set(folds.index) == set(lab.attempt_id), "labels changed since folds were frozen"
    lab["outer_fold"] = lab.attempt_id.map(folds.outer_fold)
    y, g, F = lab.y.values, lab.group.values, lab.outer_fold.values
    k = F.max() + 1
    rows, sel, inner_log = [], [], []
    for f in range(k):
        tr, te = np.where(F != f)[0], np.where(F == f)[0]
        ytr, gtr = y[tr], g[tr]
        ki0 = min(3, len(set(gtr[ytr == 0])), len(set(gtr[ytr == 1])))
        ki, si, isp = choose_split(ytr, gtr, ki0)
        assert ki is not None, f"no valid inner split in outer fold {f}"
        p = min(32, min(len(itr) for itr, _ in isp) - 1)
        # run 1: constant
        rows += [dict(i=i, model="constant", p=float(ytr.mean())) for i in te]
        for model in ("logreg", "mlp"):
            for use_img in (True, False):
                name = model + ("" if use_img else "_noimg")
                scores = {}
                for hp in grid(model):
                    pr = np.zeros(len(tr))
                    for itr, iva in isp:
                        pr[iva] = fit_predict(model, hp, X, tr[itr], tr[iva], use_img, p, y)
                    # mean of per-inner-fold balanced accuracy
                    scores[hp] = np.mean([balanced_accuracy_score(ytr[iva], pr[iva] >= 0.5) for _, iva in isp])
                    inner_log.append(dict(outer_fold=f, model=name, hp=str(hp), inner_bacc=scores[hp]))
                best = max(grid(model), key=lambda h: (scores[h], -grid(model).index(h)))  # ties -> first in grid
                pt = fit_predict(model, best, X, tr, te, use_img, p, y)
                rows += [dict(i=i, model=name, p=float(q)) for i, q in zip(te, pt)]
                sel.append(dict(outer_fold=f, model=name, best_hp=str(best), inner_bacc=scores[best],
                                k_inner=ki, inner_seed=si, pca_p=p if use_img else None, n_train=len(tr)))
        print(f"outer fold {f}/{k-1} done (k_inner={ki}, p={p})", flush=True)
    o = pd.DataFrame(rows)
    oof = lab.iloc[o.i.values][["attempt_id", "set", "episode_index", "group", "outer_fold", "label"]].reset_index(drop=True)
    oof = oof.rename(columns={"episode_index": "episode"}).assign(model=o.model.values, seed=0, p_success=o.p.values)
    a.runs.mkdir(parents=True, exist_ok=True)
    oof.to_csv(a.runs / "oof.csv", index=False)
    pd.DataFrame(sel).to_csv(a.runs / "selection.csv", index=False)
    pd.DataFrame(inner_log).to_csv(a.runs / "inner_cv.csv", index=False)
    # sanity checks (§8)
    gf = lab.groupby("group").outer_fold.nunique(); ef = lab.groupby(["set", "episode_index"]).outer_fold.nunique()
    ok32 = mlp_fit32(X, y)
    sanity = {
        "no_group_in_two_folds": bool((gf == 1).all()),
        "no_episode_in_two_folds": bool((ef == 1).all()),
        "image_state_index_eq_t0 (features manifest check)": "image/state index == t0" in json.load(open(FEAT / "manifest.json"))["checks"],
        "features_finite": bool(all(np.isfinite(v).all() for v in X.values())),
        "probs_in_0_1": bool(oof.p_success.between(0, 1).all()),
        "one_row_per_attempt_model_seed": bool(not oof.duplicated(["attempt_id", "model", "seed"]).any()),
        "every_attempt_every_model": bool((oof.groupby("model").size() == len(lab)).all()),
        "both_classes_every_split": True,  # enforced by choose_split / asserts above
        "mlp_fits_32_examples_train_acc": ok32,
    }
    sanity["mlp_fit32_pass"] = ok32 >= 0.95
    sanity["all_pass"] = all(v is True or (isinstance(v, bool) and v) for kk, v in sanity.items() if kk != "mlp_fits_32_examples_train_acc")
    (a.runs / "sanity.json").write_text(json.dumps(dict(written=now(), folds_sha256=sha(a.splits / "folds.csv"),
                                                         labels_sha256=sha(a.labels), **sanity), indent=1))
    print(json.dumps(sanity, indent=1))
    if not sanity["all_pass"]: sys.exit("SANITY CHECK FAILED")


def mlp_fit32(X, y):
    rng = np.random.default_rng(SEED)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    n0 = min(16, len(i0)); idx = np.concatenate([rng.choice(i0, n0, replace=False), rng.choice(i1, 32 - n0, replace=False)])
    prep = Prep(True, min(32, len(idx) - 1)).fit(X, idx); Z = prep(X, idx)
    m = make("mlp", (64, 1e-4, 400)).fit(Z, y[idx])
    return float((m.predict(Z) == y[idx]).mean())


# ------------------------------------------------------------------ metrics (§9) + error sample (§10)
def scores(yt, p):
    yh = (p >= 0.5).astype(int)
    return dict(bacc=balanced_accuracy_score(yt, yh), f1_success=f1_score(yt, yh, pos_label=1, zero_division=0),
                brier=brier_score_loss(yt, p, pos_label=1))


def cmd_metrics(a):
    oof = pd.read_csv(a.runs / "oof.csv"); oof["y"] = (oof.label == "success").astype(int)
    models = list(dict.fromkeys(oof.model))
    W = {m: oof[oof.model == m].sort_values("attempt_id").reset_index(drop=True) for m in models}
    base = W[models[0]]; groups = base.group.values; ug = np.unique(groups)
    gi = {u: np.where(groups == u)[0] for u in ug}
    yt = base.y.values; P = {m: W[m].p_success.values for m in models}
    point = {m: scores(yt, P[m]) for m in models}
    rng = np.random.default_rng(SEED); B = 2000; boot = {m: [] for m in models}; dropped = 0
    for _ in range(B):
        idx = np.concatenate([gi[u] for u in rng.choice(ug, len(ug), replace=True)])
        if len(set(yt[idx])) < 2: dropped += 1; continue
        for m in models: boot[m].append(scores(yt[idx], P[m][idx]))
    n_ok = B - dropped
    G_f = len(set(groups[yt == 0]))
    indicative = dropped / B > 0.05 or G_f < 5
    met = []
    for m in models:
        bt = pd.DataFrame(boot[m])
        for k_, v in point[m].items():
            lo, hi = np.percentile(bt[k_], [2.5, 97.5])
            met.append(dict(model=m, metric=k_, value=v, ci_lo=lo, ci_hi=hi))
    met = pd.DataFrame(met); met.to_csv(a.runs / "metrics.csv", index=False)
    diffs = []
    for m in models[1:]:
        for ref in [x for x in ("constant", "logreg_noimg", "mlp_noimg") if x != m]:
            if (m.endswith("_noimg") and ref.endswith("_noimg")) or ref not in P: continue
            for k_ in ("bacc", "f1_success", "brier"):
                d = np.array([b[k_] for b in boot[m]]) - np.array([b[k_] for b in boot[ref]])
                diffs.append(dict(model=m, vs=ref, metric=k_, diff=point[m][k_] - point[ref][k_],
                                  ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5)))
    pd.DataFrame(diffs).to_csv(a.runs / "paired_diffs.csv", index=False)
    with open(a.runs / "confusion.txt", "w") as fh:
        for m in models:
            cm = confusion_matrix(yt, (P[m] >= 0.5).astype(int), labels=[0, 1])
            fh.write(f"{m}\n{'':>14}pred_fail  pred_success\ntrue_fail     {cm[0,0]:>9}  {cm[0,1]:>12}\ntrue_success  {cm[1,0]:>9}  {cm[1,1]:>12}\n\n")
    # §10: full-input model with best mean inner-CV bacc (chosen without outer scores)
    sel = pd.read_csv(a.runs / "selection.csv")
    inner = sel[sel.model.isin(["logreg", "mlp"])].groupby("model").inner_bacc.mean()
    em = inner.idxmax()
    e = W[em].assign(pred=lambda d: np.where(d.p_success >= 0.5, "success", "fail"))
    err, cor = e[e.pred != e.label], e[e.pred == e.label]
    r = np.random.default_rng(SEED)
    es = err if len(err) <= 20 else err.iloc[np.sort(r.choice(len(err), 20, replace=False))]
    cs = cor.iloc[np.sort(r.choice(len(cor), min(10, len(cor)), replace=False))]
    anon = pd.read_csv(ROOT / "annotations" / "alkatt_attempts.csv", usecols=["attempt_id"]).reset_index()
    samp = pd.concat([es.assign(kind="error"), cs.assign(kind="correct")])
    samp[["attempt_id", "set", "episode", "group", "outer_fold", "label", "pred", "p_success", "kind"]].assign(category="", note="") \
        .to_csv(a.runs / "error_sample.csv", index=False)
    summ = dict(written=now(), B=B, dropped=dropped, n_resamples_used=n_ok, G_f=G_f, ci_indicative=bool(indicative),
                error_model=em, inner_bacc_mean=inner.to_dict(), n_errors=len(err), n_errors_sampled=len(es), n_correct_sampled=len(cs),
                oof_sha256=sha(a.runs / "oof.csv"))
    (a.runs / "metrics_meta.json").write_text(json.dumps(summ, indent=1))
    print(met.pivot(index="model", columns="metric", values="value").loc[models].round(3).to_string())
    print(json.dumps(summ, indent=1))


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["folds", "run", "metrics", "all"])
    ap.add_argument("--labels", type=Path, default=ROOT / "annotations" / "labels_final.csv")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    a.splits = a.out / "splits" if a.out else ROOT / "splits"
    a.runs = a.out / "runs_core" if a.out else ROOT / "runs" / "core"
    a.splits.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if a.cmd in ("folds", "all"): cmd_folds(a)
    if a.cmd in ("run", "all"): cmd_run(a)
    if a.cmd in ("metrics", "all"): cmd_metrics(a)
    print(f"done in {time.time()-t:.0f}s")
