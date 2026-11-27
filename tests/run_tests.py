"""Automated checks for the v2 offline study (ROADMAP T2-T7). Plain Python, no pytest needed.

  ~/lerobot-env/bin/python tests/run_tests.py                  # checks ~/grip
  ~/lerobot-env/bin/python tests/run_tests.py --root DIR/grip  # checks a reproduction clone (repro/reproduce.sh)

  T2 folds      no attempt / episode / cube-position group in two folds; both classes in every fold; fold labels =
                the frozen automatic labels; every trainable attempt has a fold
  T3 causality  every feature frame is at or before the prediction time for every horizon in the protocol;
                frame indices follow the documented rule; joint state / action features equal the raw dataset at
                those frames (spot check against the parquet files, so no off-by-one into the future)
  T4 freeze     frozen label rules + outputs match splits/labels_v2_freeze.json; feature arrays match manifest.json
  T5 metrics    AUROC / AUPRC / Brier / balanced accuracy vs sklearn and by hand; bootstrap CI sane and paired
                diff of a model with itself = 0; ECE by hand
  T6 controls   shuffled-label runs ~ chance; constant model has bacc 0.5
  T7 reported   the numbers quoted in HANDOFF.md / the report equal the result files
Exit code 0 only if every check passes.
"""
import argparse, hashlib, json, os, sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
ap.add_argument("--n-spot", type=int, default=60, help="state/action spot checks against the raw dataset")
A = ap.parse_args(); ROOT = Path(A.root).resolve()
if ROOT.name != "grip": sys.exit("--root must be a directory named 'grip' (the pipeline resolves ~/grip)")
os.environ["HOME"] = str(ROOT.parent)            # pipeline modules use Path.home()/"grip"
sys.path.insert(0, str(ROOT / "pipeline"))
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, balanced_accuracy_score  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail)); print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def section(t): print(f"\n== {t}")


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


ANN, SPL, FEAT, RES = ROOT / "annotations", ROOT / "splits", ROOT / "features_v2", ROOT / "results" / "v2"
import train_v2 as T  # noqa: E402

# ------------------------------------------------------------------ T2 folds
section("T2 folds")
f = pd.read_csv(SPL / "folds_v2.csv"); lab = pd.read_csv(ANN / "labels_v2_auto.csv")
att = pd.read_csv(ANN / "alkatt_attempts.csv")
check("attempt ids unique", f.attempt_id.is_unique, f"{len(f)} attempts")
check("folds are 0..4", set(f.fold) == set(range(5)))
gf = f.groupby("group").fold.nunique()
check("every cube-position group in exactly one fold", (gf == 1).all(), f"{len(gf)} groups, worst {gf.max()} folds")
ep = f.attempt_id.str.rsplit("_", n=1).str[0]
ef = f.assign(ep=ep).groupby("ep").fold.nunique()
check("every episode in exactly one fold", (ef == 1).all(), f"{len(ef)} episodes")
both = f.groupby("fold").y.agg(lambda s: set(s) == {0, 1})
check("both classes in every fold", both.all(), str(f.groupby("fold").y.agg(["size", "sum"]).values.tolist()))
m = f.merge(lab[["attempt_id", "label"]], on="attempt_id")
check("fold y = frozen automatic label", len(m) == len(f) and ((m.label == "success").astype(int) == m.y).all())
g = f.merge(att[["attempt_id", "group"]], on="attempt_id", suffixes=("", "_seg"))
check("fold groups = segmentation groups", (g.group == g.group_seg).all())
d = T.load_labels()
check("every trainable attempt has a fold", set(d.attempt_id) <= set(f.attempt_id), f"{len(d)} trainable")
for k in range(5):
    tr, te = set(f[f.fold != k].group), set(f[f.fold == k].group)
    if tr & te: break
check("no group shared between train and test of any fold", not (tr & te))

# ------------------------------------------------------------------ T3 causality
section("T3 causality")
fi = np.load(FEAT / "frame_idx.npy"); valid = np.load(FEAT / "valid.npy"); idx = pd.read_csv(FEAT / "index.csv")
tc = idx.t_close.values
expect = tc[:, None] - np.round(np.arange(16) * T.STEP * T.FPS).astype(int)[None]
check("frame_idx = t_close - round(m*0.25*30) on valid frames", (fi[valid] == np.broadcast_to(expect, fi.shape)[valid]).all())
ia = idx.merge(att[["attempt_id", "t_close"]], on="attempt_id", suffixes=("", "_seg"))
check("feature t_close = segmentation t_close", len(ia) == len(idx) and (ia.t_close == ia.t_close_seg).all())
hs = [0.25, 0.5, 1.0, 1.5, 2.0]                         # every horizon in splits/protocol_v2.json
viol = []
for h in hs:
    for W in (1, 4, 8):
        m0 = int(round(h / T.STEP))
        if m0 + W > 16: continue
        ms = list(range(m0, m0 + W)); tp = tc - h * T.FPS
        if not (fi[:, ms] <= tp[:, None] + 0.5).all(): viol.append((h, W))
        if W != 8: continue
        try: T.Feats(h, W)                                    # the training code's own assertion (default W = 8)
        except AssertionError as e: viol.append((h, W, str(e)))
check("no frame after the prediction time (all horizons x windows, incl. Feats assertion)", not viol, f"h in {hs}" if not viol else str(viol))
import grip_video as gv  # noqa: E402
rng = np.random.default_rng(0); S = np.load(FEAT / "state.npy"); Ac = np.load(FEAT / "action.npy")
ii, mm = np.nonzero(valid); pick = rng.choice(len(ii), min(A.n_spot, len(ii)), replace=False)
bad, cache = 0, {}
for j in pick:
    i, mk = ii[j], mm[j]; row = idx.iloc[i]
    if row.set not in cache:
        import glob
        files = sorted(glob.glob(str(ROOT / "datasets" / gv.DIRS[row.set] / "data/chunk-*/*.parquet")))
        cache[row.set] = pd.concat([pd.read_parquet(p, columns=["episode_index", "frame_index", "action", "observation.state"]) for p in files])
    D = cache[row.set]; r = D[(D.episode_index == row.episode_index) & (D.frame_index == fi[i, mk])]
    if len(r) != 1 or not np.allclose(np.asarray(r["observation.state"].iloc[0]), S[i, mk], atol=1e-4) \
            or not np.allclose(np.asarray(r["action"].iloc[0]), Ac[i, mk], atol=1e-4): bad += 1
check("state/action features = raw dataset at the same frame (spot check)", bad == 0, f"{len(pick)} samples, {bad} mismatches")

# ------------------------------------------------------------------ T4 freeze
section("T4 freeze")
fr = json.loads((SPL / "labels_v2_freeze.json").read_text())["sha256"]
diff = [k for k, v in fr.items() if not (ROOT / k).exists() or sha(ROOT / k) != v]
check("label rules + outputs match labels_v2_freeze.json", not diff, f"{len(fr)} files" if not diff else "differ: " + ", ".join(diff))
man = json.loads((FEAT / "manifest.json").read_text())
fd = [k for k, v in man["arrays_sha256"].items() if sha(FEAT / f"{k}.npy") != v]
check("feature arrays match their manifest hashes", not fd, ", ".join(fd))
check("features were built from the current attempts file", sha(ANN / "alkatt_attempts.csv") == man["attempts_csv_sha256"])
if (SPL / "protocol.sha256").exists():
    want = (SPL / "protocol.sha256").read_text().split()[0]
    check("midterm protocol.json matches protocol.sha256", sha(SPL / "protocol.json") == want)

# ------------------------------------------------------------------ T5 metrics
section("T5 metric code")
r = np.random.default_rng(1); y = r.integers(0, 2, 400); p = np.clip(0.3 * y + r.random(400) * 0.7, 0, 1); grp = r.integers(0, 26, 400)
mt = T.metr(y, p)
check("metr == sklearn", np.isclose(mt["auroc"], roc_auc_score(y, p)) and np.isclose(mt["auprc"], average_precision_score(y, p))
      and np.isclose(mt["brier"], brier_score_loss(y, p)) and np.isclose(mt["bacc"], balanced_accuracy_score(y, p >= 0.5)))
yy, pp = np.array([0, 0, 1, 1]), np.array([0.1, 0.6, 0.4, 0.9])
check("AUROC by hand (0.75)", np.isclose(T.metr(yy, pp)["auroc"], 0.75))
lo, hi = T.boot(y, p, grp)
check("bootstrap CI brackets the estimate and is not degenerate", lo < mt["auroc"] < hi and hi - lo > 0.01, f"[{lo:.3f}, {hi:.3f}]")
check("bootstrap is deterministic", np.allclose(T.boot(y, p, grp), (lo, hi)))
check("paired diff of a model with itself = 0", np.allclose(T.boot(y, p, grp, q=p), 0))
import extras_v2 as X  # noqa: E402
check("ECE by hand", np.isclose(X.ece(np.array([0, 1, 1, 1]), np.array([0.05, 0.95, 0.95, 0.55])), (0.05 + 0.05 * 2 + 0.45) / 4))
pc = r.random(20000); yc = (r.random(20000) < pc).astype(int)
check("ECE of a calibrated predictor ~ 0", X.ece(yc, pc) < 0.02, f"{X.ece(yc, pc):.4f}")

# ------------------------------------------------------------------ T6 controls
section("T6 negative controls")
for c in sorted((RES / "check").glob("check_*.csv")):
    q = pd.read_csv(c); a = roc_auc_score(q.y, q.p) if q.p.nunique() > 1 else 0.5
    check(f"shuffled labels {c.stem[6:]} ~ chance", 0.35 < a < 0.65, f"AUROC {a:.3f}")
met = pd.read_csv(RES / "metrics.csv").set_index("run")
sh = met.filter(like="shuffled", axis=0)
for k, rw in sh.iterrows(): check(f"{k} ~ chance", 0.35 < rw.auroc < 0.65, f"{rw.auroc:.3f}")
cons = met.filter(regex="^constant", axis=0)
check("constant model bacc = 0.5", np.allclose(cons.bacc, 0.5))

# ------------------------------------------------------------------ T7 reported numbers
section("T7 reported numbers = result files")
want = {"tmv_h0.5": (0.940, 0.913, 0.965), "logreg_mv_h0.5": (0.916, None, None), "logreg_mid_h0.5": (0.706, None, None),
        "constant_h0.5": (0.470, None, None)}
for k, (a, lo_, hi_) in want.items():
    rw = met.loc[k]; ok = abs(rw.auroc - a) < 0.0005 + 1e-9 and (lo_ is None or (abs(rw.auroc_lo - lo_) < 0.0006 and abs(rw.auroc_hi - hi_) < 0.0006))
    check(f"{k} AUROC {a}", ok, f"file {rw.auroc:.4f} [{rw.auroc_lo:.3f}, {rw.auroc_hi:.3f}]")
pr = pd.read_csv(RES / "paired.csv"); x = pr[(pr.a == "tmv_h0.5") & (pr.b == "logreg_mid_h0.5")].iloc[0]
check("paired tmv - midterm = +0.234 [0.137, 0.352]", abs(x["diff"] - 0.234) < 0.0006 and abs(x.lo - 0.137) < 0.0006 and abs(x.hi - 0.352) < 0.0006,
      f"file {x['diff']:.4f} [{x.lo:.4f}, {x.hi:.4f}]")
gd = pd.read_csv(RES / "gold.csv"); x = gd[(gd.run == "tmv_h0.5") & (gd.subset == "gold_real_attempts")].iloc[0]
check("tmv on human real attempts 0.845 (n=144)", abs(x.auroc - 0.845) < 0.0006 and x.n == 144, f"file {x.auroc:.4f}, n {x.n}")

n_fail = sum(not ok for _, ok, _ in RESULTS)
print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed" + ("" if not n_fail else f"; FAILED: {[n for n, ok, _ in RESULTS if not ok]}"))
sys.exit(1 if n_fail else 0)
