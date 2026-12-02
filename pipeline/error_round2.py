"""Final report: second round of MANUAL error analysis on the final model (tmv_h0.5, out-of-fold, threshold 0.5).

Sampling rule (fixed before any clip was viewed): seed 4672; uniformly at random 15 false positives, 10 false
negatives, 5 true positives, 5 true negatives from all eligible closes. Shown in random order with the
prediction hidden on the sheet (only an id), so categories are assigned before looking up p / y.

  python -I pipeline/error_round2.py      # -> results/v2/errors_round2/{sample.csv, key.csv, sheet_*.png}
Each sheet row: wrist (camera3) | top (camera1): t_p - 1 s, t_p, t_close, +0.5 s, +1.5 s.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import grip_video as gv

ROOT = Path.home() / "grip"; ANN = ROOT / "annotations"; RES = ROOT / "results" / "v2"; OUT = RES / "errors_round2"
SEED, H = 4672, 0.5
N = dict(FP=15, FN=10, TP=5, TN=5)
OFFS = [-H - 1.0, -H, 0.0, 0.5, 1.5]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    o = pd.read_csv(RES / "runs" / "tmv_h0.5.csv").set_index("attempt_id")
    o["pred"] = (o.p >= 0.5).astype(int)
    o["kind"] = np.select([(o.pred == 1) & (o.y == 0), (o.pred == 0) & (o.y == 1), (o.pred == 1) & (o.y == 1)],
                          ["FP", "FN", "TP"], "TN")
    rng = np.random.default_rng(SEED)
    picks = [o[o.kind == k].sample(n, random_state=int(rng.integers(1 << 31))) for k, n in N.items()]
    s = pd.concat(picks).sample(frac=1, random_state=SEED)
    s["case"] = [f"C{i:02d}" for i in range(len(s))]
    att = pd.read_csv(ANN / "alkatt_attempts.csv").set_index("attempt_id")
    s.join(att[["set", "episode_index", "attempt_k", "t_close"]])[["case", "kind", "p", "y", "set", "episode_index", "attempt_k"]].to_csv(OUT / "key.csv")
    s[["case"]].to_csv(OUT / "sample.csv")
    W, Hh, per = 224, 168, 6
    for sh in range(0, len(s), per):
        part = s.iloc[sh:sh + per]
        im = Image.new("RGB", (W * len(OFFS) * 2 + 12, Hh * len(part)), "white")
        for r, (aid, row) in enumerate(part.iterrows()):
            a = att.loc[aid]
            idx = [max(0, min(int(round(a.t_close + t * 30)), int(a.ep_len) - 1)) for t in OFFS]
            for k, cam in enumerate(["camera3", "camera1"]):
                fr = gv.frames(a.set, cam, int(a.episode_index), idx)
                for c, i in enumerate(idx):
                    im.paste(Image.fromarray(fr[i]).resize((W, Hh)), ((k * len(OFFS) + c) * W + 12 * k, r * Hh))
            ImageDraw.Draw(im).rectangle((0, r * Hh, 44, r * Hh + 14), fill="black")
            ImageDraw.Draw(im).text((3, r * Hh + 2), row.case, fill=(255, 255, 0))
        im.save(OUT / f"sheet_{sh // per}.png")
    print(s.kind.value_counts().to_string()); print("sheets", (len(s) + per - 1) // per)


if __name__ == "__main__":
    main()
