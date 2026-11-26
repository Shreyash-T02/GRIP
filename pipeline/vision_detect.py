"""Open-vocabulary detections for the automatic labelers (final report, round v2).

For every attempt in annotations/alkatt_attempts.csv, decode the wrist (camera3) and side (camera2) views at
t_close + 0, 0.25, ..., 4.0 s (17 frames; clamped at the episode end, flagged) and run OWLv2
(google/owlv2-base-patch16-ensemble, zero-shot, no training) with the queries "a white cube" and "a white bowl".
Keeps every box with score >= 0.05 (coordinates in pixels of the 640x640 padded frame; 640x480 image at the top).

This script never reads any label. It is the raw evidence; the labeling rule lives in vision_rule.py.
--pre: wrist view only at t_close - 1.5, -1.25, ..., 0 s (where the cube was before the close; used only by the
not_attempt exclusion rule, never as a model input). Output annotations/vision_boxes_pre.parquet
Output: annotations/vision_boxes.parquet
Usage: CUDA_VISIBLE_DEVICES=0 nice python -I pipeline/vision_detect.py [--pre] [--limit N]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

sys.path.insert(0, str(Path(__file__).parent))
import grip_video as gv
from transformers import Owlv2Processor, Owlv2ForObjectDetection

ROOT = Path.home() / "grip"; ANN = ROOT / "annotations"
MODEL = "google/owlv2-base-patch16-ensemble"
QUERIES = ["a white cube", "a white bowl"]
OFFS = np.round(np.arange(0, 4.0001, 0.25), 2)
CAMS = ["camera3", "camera2"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int); ap.add_argument("--pre", action="store_true"); a = ap.parse_args()
    offs, cams = (np.round(np.arange(-1.5, 0.0001, 0.25), 2), ["camera3"]) if a.pre else (OFFS, CAMS)
    att = pd.read_csv(ANN / "alkatt_attempts.csv")
    if a.limit: att = att.head(a.limit)
    proc = Owlv2Processor.from_pretrained(MODEL)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL).cuda().eval().half()
    rows, t = [], time.time()
    for n, r in enumerate(att.itertuples()):
        last = int(r.ep_len) - 1
        idx = [int(round(r.t_close + o * gv.FPS)) for o in offs]
        clamped = [i > last or i < 0 for i in idx]; idx = [min(max(i, 0), last) for i in idx]
        for cam in cams:
            fr = gv.frames(r.set, cam, int(r.episode_index), idx)
            ims = [fr[i] for i in idx]
            inp = proc(text=[QUERIES] * len(ims), images=ims, return_tensors="pt").to("cuda")
            inp["pixel_values"] = inp["pixel_values"].half()
            with torch.no_grad():
                out = model(**inp)
            S = max(ims[0].shape[:2])
            res = proc.post_process_grounded_object_detection(out, threshold=0.05, target_sizes=[(S, S)] * len(ims))
            for off, cl, rr in zip(offs, clamped, res):
                for s, q, b in zip(rr["scores"].tolist(), rr["labels"].tolist(), rr["boxes"].tolist()):
                    rows.append((r.attempt_id, cam, float(off), cl, QUERIES[q], s, *b))
        if n % 100 == 0:
            print(f"{n}/{len(att)}  {time.time() - t:.0f}s", flush=True)
    df = pd.DataFrame(rows, columns=["attempt_id", "cam", "off", "clamped", "query", "score", "x0", "y0", "x1", "y1"])
    out = ANN / ("vision_boxes" + ("_pre" if a.pre else "") + ("_test" if a.limit else "") + ".parquet")
    df.to_parquet(out, index=False); print("wrote", out, len(df), "boxes", f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
