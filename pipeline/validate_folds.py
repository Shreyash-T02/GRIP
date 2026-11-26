"""Independent pre-training check of splits/folds.csv (FINAL-2 §6-§8). Trains nothing, writes splits/folds_validation.json.
Reads the source files directly rather than reusing train_core's checks.
Usage: python -I pipeline/validate_folds.py"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

R = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
res = {}
def check(name, ok, detail=""):
    res[name] = dict(ok=bool(ok), detail=str(detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail != "" else ""))

lab = pd.read_csv(R / "annotations/labels_final.csv")
ini = pd.read_csv(R / "annotations/labels_initial.csv")
att = pd.read_csv(R / "annotations/alkatt_attempts.csv")
idx = pd.read_csv(R / "features/attempts_index.csv")
fol = pd.read_csv(R / "splits/folds.csv")
meta = json.loads((R / "splits/folds_meta.json").read_text())
man = json.loads((R / "features/manifest.json").read_text())
pos = pd.read_csv(R / "annotations/alkatt_positions.csv")

# provenance
check("labels hash == folds_meta", sha(R / "annotations/labels_final.csv") == meta["labels_sha256"])
check("folds hash == folds_meta", sha(R / "splits/folds.csv") == meta["folds_sha256"])
check("protocol hash == frozen", sha(R / "splits/protocol.json") == (R / "splits/protocol.sha256").read_text().split()[0])
check("feature arrays == manifest", all(sha(R / f"features/{k}.npy") == v for k, v in man["arrays_sha256"].items()))
check("no model has been run", not (R / "runs/core").exists())

# membership
y = lab[lab.label.isin(["success", "fail"])]
check("fold rows == final success/fail rows", set(fol.attempt_id) == set(y.attempt_id) and len(fol) == len(y), f"{len(fol)} rows")
check("each attempt once", not fol.attempt_id.duplicated().any())
check("excluded attempts absent", not set(fol.attempt_id) & set(lab[lab.label == "exclude"].attempt_id))
m = fol.merge(y, on="attempt_id", suffixes=("", "_l"))
check("fold labels == final labels", (m.label == m.label_l).all())
truth = att.set_index("attempt_id")
check("group == segmenter's group", (fol.group.values == truth.loc[fol.attempt_id, "group"].values).all())
check("episode == segmenter's episode", (fol.episode_index.values == truth.loc[fol.attempt_id, "episode_index"].values).all())
check("all attempts have features", set(fol.attempt_id) <= set(idx.attempt_id))

# leakage
f = fol.outer_fold
gf = fol.groupby("group").outer_fold.nunique()
check("no cube position in two folds", (gf == 1).all(), f"{len(gf)} positions")
check("no episode in two folds", (fol.groupby(["set", "episode_index"]).outer_fold.nunique() == 1).all(), f"{fol.groupby(['set','episode_index']).ngroups} episodes")
shared = fol.groupby("group").set.nunique()
check("positions shared by 2 sets stay together", (fol[fol.group.isin(shared[shared > 1].index)].groupby("group").outer_fold.nunique() == 1).all(), f"{(shared > 1).sum()} span 2 sets")

# k rule and class balance
c = lab.pivot_table(index="group", columns="label", values="attempt_id", aggfunc="count", fill_value=0)
Gf, Gs = int((c.fail > 0).sum()), int((c.success > 0).sum())
k0 = min(5, Gf, Gs); k = int(f.max()) + 1
check("k == min(5,|G_f|,|G_s|)", k == k0 == meta["k"], f"k={k}, G_f={Gf}, G_s={Gs}")
check("go/no-go: k>=3 and >=15 fails", k >= 3 and (y.label == "fail").sum() >= 15, f"{(y.label=='fail').sum()} fails, {(y.label=='success').sum()} successes")
yy = (fol.label == "success").astype(int).values
both = [len(set(yy[f == i])) == 2 and len(set(yy[f != i])) == 2 for i in range(k)]
check("both classes in every held-out and train part", all(both))

# reproducibility, from scratch
srt = fol.sort_values("attempt_id")
ys, gs = (srt.label == "success").astype(int).values, srt.group.values
sp = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=meta["seed"]).split(np.zeros(len(ys)), ys, gs))
re_f = np.zeros(len(ys), int)
for i, (_, te) in enumerate(sp): re_f[te] = i
check("folds reproduce from seed", (re_f == srt.outer_fold.values).all(), f"seed {meta['seed']}")

# inner CV feasibility (§7.4)
inner = {}
for i in range(k):
    t = srt[srt.outer_fold != i]; yt, gt = (t.label == "success").astype(int).values, t.group.values
    ki = min(3, len(set(gt[yt == 0])), len(set(gt[yt == 1]))); ok = False
    for s in range(467, 477):
        s_ = list(StratifiedGroupKFold(n_splits=ki, shuffle=True, random_state=s).split(np.zeros(len(yt)), yt, gt))
        if all(len(set(yt[a])) == 2 and len(set(yt[b])) == 2 and not set(gt[a]) & set(gt[b]) for a, b in s_):
            ok = True; inner[i] = dict(k_inner=ki, seed=s, val_success_min=int(min(yt[b].sum() for _, b in s_))); break
    if not ok: inner[i] = None
check("valid grouped inner CV in every outer fold", all(inner.values()), inner)

# input timing
tt = truth.loc[fol.attempt_id]
check("t0 < t_close < act_end", ((tt.t0 < tt.t_close) & (tt.t_close < tt.act_end)).all())
ix = idx.set_index("attempt_id").loc[fol.attempt_id]
check("feature windows == segmenter", (ix.t0.values == tt.t0.values).all() and (ix.t_close.values == tt.t_close.values).all() and (ix.act_end.values == tt.act_end.values).all())

# preservation
fin_i = ini.merge(lab, on="attempt_id", suffixes=("_i", "_f"))
unexplained = fin_i[(fin_i.label_i != fin_i.label_f) & ~fin_i.source_f.isin(["review_A2", "adjudicated"])]
check("every final vs initial change has a source", len(unexplained) == 0, f"{(fin_i.label_i != fin_i.label_f).sum()} changed")

# information only
print("\nPer fold (fail/success by set):")
print(fol.pivot_table(index="outer_fold", columns=["set", "label"], values="attempt_id", aggfunc="count", fill_value=0).to_string())
print("\nPer fold totals:")
print(fol.groupby("outer_fold").agg(n=("label", "size"), success=("label", lambda s: (s == "success").sum()), fail=("label", lambda s: (s == "fail").sum()), groups=("group", "nunique")).to_string())
print("\nGroups per fold:", {int(i): sorted(g.group.unique()) for i, g in fol.groupby("outer_fold")})
print("\nSeen/unseen by fold:", fol.assign(fam=fol.group.str[0]).groupby(["outer_fold", "fam"]).size().unstack(fill_value=0).to_dict("index"))
print("\nSets:", fol.groupby(["set", "label"]).size().unstack(fill_value=0).to_dict("index"))
print("Attempt index by class:", fol.assign(k=truth.loc[fol.attempt_id, "attempt_k"].values).groupby(["k", "label"]).size().unstack(fill_value=0).to_dict("index"))
gmap = fol.groupby("group").outer_fold.first()
J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
p = pos.groupby("group")[J].median()
d = pd.DataFrame(np.linalg.norm(p.values[:, None] - p.values[None], axis=2), index=p.index, columns=p.index)
near = []
for a in gmap.index:
    for b in gmap.index:
        if a < b and gmap[a] != gmap[b]: near.append((round(float(d.loc[a, b]), 1), a, b))
near.sort()
print("\nClosest poses in DIFFERENT folds (5-D joint distance; 3 x within-block spread is about 8):", near[:6])
n_near_lt8 = sum(x[0] < 8 for x in near)
print("pairs under 8:", n_near_lt8, "| S-U pairs among them:", sum(x[0] < 8 and x[1][0] != x[2][0] for x in near))

allok = all(v["ok"] for v in res.values())
out = dict(written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), all_pass=allok, labels_sha256=meta["labels_sha256"], folds_sha256=meta["folds_sha256"], checks=res,
           closest_cross_fold_poses=near[:6], cross_fold_pairs_under_8=n_near_lt8)
(R / "splits/folds_validation.json").write_text(json.dumps(out, indent=1))
print("\nALL PASS" if allok else "\nVALIDATION FAILED"); sys.exit(0 if allok else 1)
