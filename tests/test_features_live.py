"""Checks for pipeline/features_live.py (own-robot trials -> v2 feature format). Plain Python, no pytest.

  ~/lerobot-env/bin/python tests/test_features_live.py [--feat features_live_sim] [--runs hardware/runs/sim]

  U1  tick -> video-frame mapping with a dropped camera frame (synthetic mp4 whose frame k is painted with value k)
  E1  frame m=0 is exactly the first 'close' tick; no sampled frame after it (causal); indices follow the rule
  E2  joint state/action: LeRobot units map back to the recorded sim radians (joint map round trip); m=0 = close tick q
  E3  labels = vision label of trials.jsonl; one row per recorded trial; features finite, non-zero on valid frames
  E4  arrays match the manifest hashes
"""
import argparse, hashlib, json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "hardware"))
ap = argparse.ArgumentParser(); ap.add_argument("--feat", default=str(ROOT / "features_live_sim"))
ap.add_argument("--runs", default=str(ROOT / "hardware" / "runs" / "sim")); A = ap.parse_args()
RES = []


def check(name, cond, detail=""):
    RES.append(bool(cond)); print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


import features_live as FL  # noqa: E402
import cv2  # noqa: E402

# U1: synthetic recording, camera fails on ticks 3 and 7
with tempfile.TemporaryDirectory() as td:
    ticks = [dict(cams={"d415": "error: x" if k in (3, 7) else "ok"}) for k in range(12)]
    w = cv2.VideoWriter(str(Path(td) / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48)); vals = []
    for k, t in enumerate(ticks):
        if t["cams"]["d415"] == "ok": w.write(np.full((48, 64, 3), 20 * k, np.uint8)); vals.append(20 * k)
    w.release()
    m = FL.tick_to_video(ticks, "d415")
    check("U1 dropped ticks have no frame", 3 not in m and 7 not in m and len(m) == 10)
    fr = FL.video_frames(Path(td) / "v.mp4", list(m.values()))
    err = max(abs(float(fr[m[k]].mean()) - 20 * k) for k in m)
    check("U1 each tick gets its own frame after a drop", err < 4, f"max brightness error {err:.1f} (frame k painted 20*k)")

F = Path(A.feat)
if not (F / "index.csv").exists(): sys.exit(f"{F} missing: run pipeline/features_live.py --sim first")
idx = pd.read_csv(F / "index.csv"); lab = pd.read_csv(F / "labels_live.csv")
fi, valid = np.load(F / "frame_idx.npy"), np.load(F / "valid.npy")
st, st_s, ac, ac_s = (np.load(F / f"{k}.npy") for k in ("state", "state_sim", "action", "action_sim"))
D = np.load(F / "dino_b14.npy").astype(np.float32); cv = np.load(F / "cam_valid.npy")
from grip_live.jointmap import JointMap  # noqa: E402

recs = {}
for sess in Path(A.runs).rglob("grasp_*"):
    if (sess / "trials.jsonl").exists():
        S = json.loads((sess / "session.json").read_text())
        for line in (sess / "trials.jsonl").read_text().splitlines():
            r = json.loads(line); recs[f"{sess.name}_{r['idx']:04d}"] = (r, sess, S)
bad_close = bad_causal = bad_rt = bad_q = 0
for i, row in idx.iterrows():
    r, sess, S = recs[row.attempt_id]; ticks = json.loads((sess / "trials" / f"{r['idx']:04d}" / "frames.json").read_text())["ticks"]
    first_close = next(k for k, t in enumerate(ticks) if t["phase"] == "close")
    bad_close += fi[i, 0] != first_close or row.t_close != first_close
    bad_causal += (fi[i][valid[i]] > row.t_close).any() or not (np.diff(fi[i]) < 0).all()
    jm = JointMap(S["cfg"]["jointmap"])
    for m in np.nonzero(valid[i])[0]:
        q = jm.to_sim(st[i, m, :5], st[i, m, 5])
        bad_rt += not np.allclose(q[:5], st_s[i, m, :5], atol=1e-4)
    bad_q += not np.allclose(st_s[i, 0], ticks[first_close]["q"], atol=1e-5) or not np.allclose(ac_s[i, 0], ticks[first_close]["cmd"], atol=1e-5)
n = len(idx)
check("E1 m=0 is the first 'close' tick", bad_close == 0, f"{n} trials")
check("E1 frames strictly before/at t_close, decreasing", bad_causal == 0)
off = np.round(np.arange(16) * 0.25 * 30).astype(int)
check("E1 frame_idx = t_close - round(m*7.5)", (fi == idx.t_close.values[:, None] - off).all())
check("E2 joint-map round trip (LeRobot units -> sim rad)", bad_rt == 0)
check("E2 m=0 state/action = recorded q/cmd at the close tick", bad_q == 0)
L = {k: v[0]["label"] for k, v in recs.items()}
want = lab.attempt_id.map(lambda a: "uncertain" if L[a]["vision_held"] is None else ("success" if L[a]["vision_held"] else "fail"))
check("E3 labels = vision label from trials.jsonl", (want == lab.label).all() and len(lab) == n)
n_rec = sum(1 for k, (r, s, S) in recs.items() if r.get("status") == "ok" and (s / "trials" / f"{r['idx']:04d}" / "frames.json").exists())
check("E3 one row per recorded trial", n == n_rec, f"{n} rows, {n_rec} recorded")
vm = valid[:, None, :] & cv[:, :, None]
check("E3 features finite and non-zero on every valid frame", np.isfinite(D).all() and (np.abs(D).sum(-1)[vm] > 0).all(),
      f"{int(vm.sum())} frames; cams recorded {cv.sum(0).tolist()}")
man = json.loads((F / "manifest.json").read_text())
check("E4 arrays match manifest hashes", all(hashlib.sha256((F / f"{k}.npy").read_bytes()).hexdigest() == v for k, v in man["arrays_sha256"].items()))
print(f"\n{sum(RES)}/{len(RES)} checks passed"); sys.exit(0 if all(RES) else 1)
