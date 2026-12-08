"""Part B W3 INTERIM summary (splits/protocol_wm_amend4.json): metrics and paired tests of the K=1 interim run,
video quality of the imagined frames, world-model latency. Uses evaluate.metr / evaluate.boot unchanged.
  python interim_report.py [--wms zs,ft]
"""
import argparse, glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import evaluate as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--wms", default="zs"); a = ap.parse_args()
    from sklearn.metrics import roc_auc_score
    R = E.OUT / "runs"; runs = {f.stem: pd.read_csv(f) for f in sorted(R.glob("*.csv"))}
    gold = pd.read_csv(ROOT / "annotations/gold_v2.csv"); gold = gold[gold.label.isin(["success", "fail"])].set_index("attempt_id")
    for ref, f in [("R1_partA_tmv_fixedcams", "tmv_h0.5_cams01"), ("R2_partA_tmv_allcams", "tmv_h0.5")]:
        o = pd.read_csv(ROOT / "results/v2/runs" / f"{f}.csv"); o["thr"] = 0.5; runs[ref] = o
    out = dict(metrics=[], human=[], paired=[], video={}, latency={})
    for k, o in runs.items():
        out["metrics"].append(dict(run=k, **{x: (float(v) if not isinstance(v, str) else v) for x, v in E.metr(o).items()}))
        h = o[o.attempt_id.isin(gold.index)].copy(); h["y"] = (gold.loc[h.attempt_id].label.values == "success").astype(int)
        out["human"].append(dict(run=k, n=len(h), auroc=float(roc_auc_score(h.y, h.p))))
    pairs = [("M4", "M1")]
    for wm in a.wms.split(","):
        pairs += [(f"M3_{wm}_real_k1", "M4"), (f"M2_{wm}_real_k1", "M1"), (f"M3_{wm}_real_k1", "M1"), ("C1", f"M3_{wm}_real_k1"), (f"M3_{wm}_real_k1", f"M3_{wm}_zero_k1")]
    pairs += [("C1", "M1"), ("M1", "R1_partA_tmv_fixedcams")]
    for A, B in pairs:
        if A not in runs or B not in runs: continue
        oa = runs[A]; ob = runs[B].set_index("attempt_id"); oa = oa[oa.attempt_id.isin(ob.index)]; q = ob.loc[oa.attempt_id].p.values
        lo, hi = E.boot(oa.y.values, oa.p.values, oa.group.values, q=q)
        out["paired"].append(dict(a=A, b=B, diff=float(roc_auc_score(oa.y, oa.p) - roc_auc_score(oa.y, q)), lo=float(lo), hi=float(hi)))
    for wm in a.wms.split(","):
        run = f"{wm}_real_k1"; f = E.FEAT / f"imag_{run}.npz"; l = E.FEAT / f"lpips_{run}.npz"
        if f.exists():
            z = np.load(f); out["video"][run] = dict(dino_cos_per_step=np.nanmean(z["cos"], (0, 1, 2)).round(3).tolist(),
                                                      psnr_per_step=np.nanmean(z["psnr"], (0, 1, 2)).round(2).tolist())
            r = np.load(E.FEAT / "real.npz"); tp = r["dino_tp"].astype(np.float32)[:, :, None]; fu = r["fut_dino"].astype(np.float32)
            out["video"]["copy_last_frame_dino_cos_per_step"] = (1 - (tp * fu).sum(-1) / np.linalg.norm(tp, axis=-1) / np.linalg.norm(fu, axis=-1)).mean((0, 1)).round(3).tolist()
        if l.exists(): out["video"][run]["lpips_per_step"] = np.nanmean(np.load(l)["lpips"], (0, 1, 2)).round(3).tolist()
        recs = [json.loads(x) for g in glob.glob(str(HERE / f"cache/imag/{run}/log_shard*.jsonl")) for x in open(g)]
        if recs: out["latency"][run] = dict(n=len(recs), median_sec_wm_per_close_K1_2cams=float(np.median([r["sec_wm"] for r in recs])))
    E.OUT.mkdir(parents=True, exist_ok=True); json.dump(out, open(E.OUT / "interim_k1.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(out["metrics"])[["run", "n", "auroc", "auroc_lo", "auroc_hi", "bacc", "f1_success", "brier"]].round(3).to_string(index=False))
    print(pd.DataFrame(out["human"]).round(3).to_string(index=False)); print(pd.DataFrame(out["paired"]).round(3).to_string(index=False))
    print(json.dumps(out["video"], indent=1)); print(json.dumps(out["latency"]))


if __name__ == "__main__":
    main()
