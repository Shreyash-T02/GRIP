"""Error analysis of the primary v2 model (tmv_h0.5, out-of-fold predictions).

  python -I pipeline/error_analysis_v2.py
Outputs (results/v2/errors/):
  by_set.csv          AUROC / bacc / prevalence per policy set (ACT/SmolVLA, seen/unseen positions)
  by_group.csv        per cube-position group
  by_label_agreement.csv  error rate vs how strongly the automatic annotators agreed on the label
  calibration.csv     reliability bins
  errors_top.csv      most confident false positives / false negatives (+ annotator votes, human gold if any)
  sheet_fp.png, sheet_fn.png  wrist (camera3) + side (camera2) frames: input window (t_p-1, t_p) | outcome (+0.5, +1.5 s)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
import grip_video as gv

ROOT = Path.home() / "grip"; ANN = ROOT / "annotations"; RES = ROOT / "results" / "v2"; OUT = RES / "errors"
RUN, H, N_SHEET = "tmv_h0.5", 0.5, 10


def met(y, p):
    return dict(n=len(y), pos=int(y.sum()), prev=round(y.mean(), 3),
                auroc=roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan,
                bacc=balanced_accuracy_score(y, p >= 0.5) if 0 < y.sum() < len(y) else np.nan,
                err=float(((p >= 0.5) != y).mean()))


def sheet(df, path):
    att = pd.read_csv(ANN / "alkatt_attempts.csv").set_index("attempt_id")
    offs = [-H - 1.0, -H, 0.5, 1.5]; W, Hh = 192, 144
    im = Image.new("RGB", (W * len(offs) * 2 + 8, Hh * len(df)), "white")
    for r, (aid, row) in enumerate(df.iterrows()):
        a = att.loc[aid]; idx = [max(0, min(int(round(a.t_close + o * 30)), int(a.ep_len) - 1)) for o in offs]
        for k, cam in enumerate(["camera3", "camera2"]):
            fr = gv.frames(a.set, cam, int(a.episode_index), idx)
            for c, i in enumerate(idx):
                im.paste(Image.fromarray(fr[i]).resize((W, Hh)), ((k * len(offs) + c) * W + 8 * k, r * Hh))
        ImageDraw.Draw(im).text((3, r * Hh + 3), f"{aid} p={row.p:.2f} y={row.y}", fill=(255, 0, 0))
    im.save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    o = pd.read_csv(RES / "runs" / f"{RUN}.csv").set_index("attempt_id")
    att = pd.read_csv(ANN / "alkatt_attempts.csv").set_index("attempt_id")
    lab = pd.read_csv(ANN / "labels_v2_auto.csv").set_index("attempt_id")
    gold = pd.read_csv(ANN / "gold_v2.csv").set_index("attempt_id")
    o = o.join(att[["set", "family", "attempt_k"]]).join(lab[["gripper", "vision", "timing", "p_success"]]).join(gold[["label", "reason"]].add_prefix("gold_"))
    o["pred"] = (o.p >= 0.5).astype(int)
    pd.DataFrame({s: met(x.y.values, x.p.values) for s, x in o.groupby("set")}).T.round(3).to_csv(OUT / "by_set.csv")
    pd.DataFrame({s: met(x.y.values, x.p.values) for s, x in o.groupby("group")}).T.round(3).to_csv(OUT / "by_group.csv")
    o["first_attempt"] = o.attempt_k == 0
    pd.DataFrame({s: met(x.y.values, x.p.values) for s, x in o.groupby("first_attempt")}).T.round(3).to_csv(OUT / "by_first_attempt.csv")
    # label agreement: number of annotators voting with the final label (0-3)
    fin = np.where(o.y == 1, "success", "fail")
    o["n_agree"] = sum((o[k] == fin).astype(int) for k in ["gripper", "vision", "timing"])
    o["n_against"] = sum(((o[k] != fin) & o[k].isin(["success", "fail"])).astype(int) for k in ["gripper", "vision", "timing"])
    ag = o.groupby(["n_against"]).apply(lambda x: pd.Series(met(x.y.values, x.p.values))).round(3)
    ag.to_csv(OUT / "by_label_agreement.csv")
    bins = pd.cut(o.p, np.linspace(0, 1, 11), include_lowest=True)
    cal = o.groupby(bins, observed=True).agg(n=("y", "size"), mean_p=("p", "mean"), frac_pos=("y", "mean")).round(3)
    cal.to_csv(OUT / "calibration.csv")
    fp = o[(o.pred == 1) & (o.y == 0)].sort_values("p", ascending=False)
    fn = o[(o.pred == 0) & (o.y == 1)].sort_values("p")
    cols = ["set", "group", "attempt_k", "y", "p", "gripper", "vision", "timing", "p_success", "gold_label", "gold_reason"]
    pd.concat([fp.head(25)[cols].assign(kind="FP"), fn.head(25)[cols].assign(kind="FN")]).to_csv(OUT / "errors_top.csv")
    sheet(fp.head(N_SHEET), OUT / "sheet_fp.png"); sheet(fn.head(N_SHEET), OUT / "sheet_fn.png")
    print("overall", met(o.y.values, o.p.values)); print("FP", len(fp), "FN", len(fn))
    print(pd.read_csv(OUT / "by_set.csv", index_col=0).to_string()); print(pd.read_csv(OUT / "by_first_attempt.csv", index_col=0).to_string())
    print(ag.to_string()); print(cal.to_string())
    print(pd.read_csv(OUT / "by_group.csv", index_col=0).auroc.describe().round(3).to_string())


if __name__ == "__main__":
    main()
