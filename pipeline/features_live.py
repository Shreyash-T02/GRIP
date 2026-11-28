"""Own-robot (GRIP-Live) grasp trials -> the SAME feature format as features_v2, so train_v2's models run on them.

Input: hardware/runs/**/grasp_*/ sessions written by hardware/grasp_executor.py (trials.jsonl + trials/NNNN/ recordings,
synced to the server by hardware/sync_runs.py).

Per trial, frames at   f_m = t_close - round(m * 0.25 s * 30 Hz),  m = 0..15, where t_close is the control tick at which
the 'close' phase starts (exact, from the controller; no segmentation). One control tick = one recorded frame at 30 Hz.
Frames before the recording start are masked (valid=False). A camera that failed on a tick has no video frame for it:
video frame k belongs to the k-th tick with that camera 'ok' (frames.json), and a sampled tick without a frame is masked.

Per frame, identical to features_v2: pad-to-square -> 224 bilinear antialias -> ImageNet norm ->
  DINOv2-B [CLS ; mean patch] (1536, fp16 autocast) and ResNet-18 (512).
Joints, in the units of the Alkatt datasets (LeRobot so101_follower: degrees, gripper 0..100), via the session's
joint map: state = measured, action = commanded; the raw sim-radian values are kept too.

Outputs <out>/ (default features_live/, or features_live_sim/ with --sim):
  index.csv        attempt_id (<session>_<trial>), set (session), episode_index (trial), t_close (tick), group (session)
  dino_b14.npy (N,C,16,1536) f16, resnet18.npy (N,C,16,512) f16    C = cameras in `cams` (d415 scene, d435 wrist)
  cam_valid.npy (N,C) bool      camera recorded in this trial (False = not installed yet -> features are zeros)
  valid.npy (N,16) bool, frame_idx.npy (N,16) int (tick), state.npy / action.npy (N,16,6), state_sim.npy / action_sim.npy
  labels_live.csv  label (success | fail | uncertain; from the vision label), stall_held, agree, perturbation, truth (sim)
  check.png, manifest.json (hashes, versions, sessions)

  CUDA_VISIBLE_DEVICES=1 nice -n 10 ~/lerobot-env/bin/python -I pipeline/features_live.py [--sim] [--runs DIR] [--out DIR]
  ... features_live.py --selftest     # encoder/preprocessing == features_v2 on stored Alkatt frames, then exit
"""
import argparse, glob, hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "hardware"))
M, STEP_S, FPS = 16, 0.25, 30
CAMS = ["d415", "d435"]


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Encoder:
    """The features_v2 encoders and preprocessing, unchanged."""

    def __init__(self, dev="cuda"):
        import torch, torchvision
        from transformers import AutoModel
        self.torch, self.dev = torch, dev
        self.dino = AutoModel.from_pretrained("facebook/dinov2-base").eval().to(dev)
        rn = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); rn.fc = torch.nn.Identity()
        self.rn = rn.eval().to(dev)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def __call__(self, imgs224):
        """imgs224: (B,224,224,3) uint8 RGB (already pad_resize'd) -> (dino (B,1536), resnet (B,512)) float32."""
        torch = self.torch
        with torch.no_grad():
            t = torch.from_numpy(np.ascontiguousarray(imgs224)).to(self.dev).permute(0, 3, 1, 2).float() / 255
            t = (t - self.mean) / self.std
            with torch.autocast("cuda", dtype=torch.float16):
                h = self.dino(pixel_values=t).last_hidden_state
                fd = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1); fr = self.rn(t)
        return fd.float().cpu().numpy(), fr.float().cpu().numpy()


def selftest(enc, n=24):
    """Re-encode stored Alkatt frames and compare with features_v2: proves the preprocessing + encoders are identical."""
    from features import pad_resize
    import grip_video as gv
    idx = pd.read_csv(ROOT / "features_v2/index.csv"); fi = np.load(ROOT / "features_v2/frame_idx.npy")
    D = np.load(ROOT / "features_v2/dino_b14.npy", mmap_mode="r"); R = np.load(ROOT / "features_v2/resnet18.npy", mmap_mode="r")
    cams = ["camera1", "camera2", "camera3"]; rng = np.random.default_rng(0); worst_d = worst_r = 0.0
    for i in rng.choice(len(idx), n, replace=False):
        c = int(rng.integers(3)); m = int(rng.integers(0, 4)); f = int(fi[i, m])
        if f < 0: continue
        img = gv.frames(idx.set[i], cams[c], int(idx.episode_index[i]), [f])[f]
        fd, fr = enc(pad_resize(img)[None])
        ref_d, ref_r = np.asarray(D[i, c, m], np.float32), np.asarray(R[i, c, m], np.float32)
        cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
        worst_d, worst_r = max(worst_d, 1 - cos(fd[0], ref_d)), max(worst_r, 1 - cos(fr[0], ref_r))
    ok = worst_d < 1e-3 and worst_r < 1e-3
    print(f"selftest vs features_v2 on {n} Alkatt frames: worst 1-cos DINOv2 {worst_d:.2e}, ResNet {worst_r:.2e} -> {'PASS' if ok else 'FAIL'}")
    return ok


def tick_to_video(ticks, cam):
    """{control tick: video frame number}. The recorder writes a frame only on ticks where the camera read was 'ok'."""
    out, k = {}, 0
    for ti, t in enumerate(ticks):
        if t["cams"].get(cam) == "ok": out[ti] = k; k += 1
    return out


def video_frames(path, want):
    """Decode an mp4 sequentially; return {k: RGB frame} for the frame numbers in `want`."""
    import cv2
    cap = cv2.VideoCapture(str(path)); out, k, want = {}, 0, set(want)
    while want and k <= max(want):
        ok, fr = cap.read()
        if not ok: break
        if k in want: out[k] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        k += 1
    cap.release(); return out


def load_trials(runs, sim):
    """Sessions under `runs` whose session.json says sim == `sim` (real data never mixes with sim sessions,
    which also live under hardware/runs/: sim/ and laptop_sim/)."""
    rows = []
    for sess in sorted(Path(runs).rglob("grasp_*")):
        if not (sess / "trials.jsonl").exists() or not (sess / "session.json").exists(): continue
        S = json.loads((sess / "session.json").read_text())
        if bool(S.get("sim")) != sim: continue
        for line in (sess / "trials.jsonl").read_text().splitlines():
            r = json.loads(line); tdir = sess / "trials" / f"{r['idx']:04d}"
            if r.get("status") != "ok" or not (tdir / "frames.json").exists(): continue
            rows.append((sess, S, r, tdir))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true"); ap.add_argument("--runs"); ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    runs = Path(a.runs) if a.runs else ROOT / "hardware" / "runs" / ("sim" if a.sim else "")
    out = Path(a.out) if a.out else ROOT / ("features_live_sim" if a.sim else "features_live")
    enc = Encoder()
    if not selftest(enc): sys.exit("encoder differs from features_v2; refusing to write features")
    if a.selftest: return
    from features import pad_resize
    from grip_live.jointmap import JointMap
    rows = load_trials(runs, a.sim)
    if not a.sim: rows = [x for x in rows if "/sim/" not in str(x[0])]
    if a.limit: rows = rows[:a.limit]
    n = len(rows); print(f"{n} trials from {len({str(x[0]) for x in rows})} sessions under {runs}")
    if not n: sys.exit("no recorded trials found")
    off = np.round(np.arange(M) * STEP_S * FPS).astype(int)
    F_d = np.zeros((n, len(CAMS), M, 1536), np.float16); F_r = np.zeros((n, len(CAMS), M, 512), np.float16)
    cam_valid = np.zeros((n, len(CAMS)), bool); valid = np.zeros((n, M), bool); fi = np.zeros((n, M), int)
    st, ac = np.zeros((n, M, 6), np.float32), np.zeros((n, M, 6), np.float32); st_s, ac_s = st.copy(), ac.copy()
    index, labels, samples = [], [], {}; t0 = time.time()
    for i, (sess, S, r, tdir) in enumerate(rows):
        fr = json.loads((tdir / "frames.json").read_text()); ticks = fr["ticks"]
        ph = {}
        for p in r["phases"]: ph.setdefault(p[0], p[2])      # first occurrence (place() repeats phase names)
        tc = int(ph["close"])
        assert ticks[tc]["phase"] == "close" and (tc == 0 or ticks[tc - 1]["phase"] != "close"), f"{tdir}: close tick mismatch"
        fi[i] = tc - off; valid[i] = fi[i] >= 0
        jm = JointMap(S["cfg"]["jointmap"])
        for m in range(M):
            if not valid[i, m]: continue
            t = ticks[fi[i, m]]; st_s[i, m], ac_s[i, m] = t["q"], t["cmd"]
            for src, dst in ((t["q"], st), (t["cmd"], ac)):
                deg, g = jm.to_real(np.array(src)); dst[i, m] = np.r_[deg, g]
        for c, cam in enumerate(CAMS):
            mp4 = tdir / f"{cam}.mp4"
            if not mp4.exists(): continue
            vid_of_tick = tick_to_video(ticks, cam)
            want = {int(fi[i, m]): vid_of_tick.get(int(fi[i, m])) for m in range(M) if valid[i, m]}
            frames = video_frames(mp4, [v for v in want.values() if v is not None])
            imgs, ms = [], []
            for m in range(M):
                v = want.get(int(fi[i, m])) if valid[i, m] else None
                if v is None or v not in frames: continue
                imgs.append(pad_resize(frames[v])); ms.append(m)
            if not imgs: continue
            fd, frs = enc(np.stack(imgs)); F_d[i, c, ms] = fd; F_r[i, c, ms] = frs; cam_valid[i, c] = True
            if len(samples) < 6 and c == 0 and 0 in ms and 8 in ms: samples[i] = [imgs[ms.index(0)], imgs[ms.index(8)]]
        aid = f"{sess.name}_{r['idx']:04d}"
        index.append(dict(attempt_id=aid, set=sess.name, episode_index=r["idx"], t_close=tc, group=sess.name))
        L, p = r["label"], r["pert"]
        lab = "uncertain" if L.get("vision_held") is None else ("success" if L["vision_held"] else "fail")
        labels.append(dict(attempt_id=aid, label=lab, vision_held=L.get("vision_held"), stall_held=L.get("stall_held"),
                           agree=L.get("agree"), n_obj=L.get("n_obj"), grip_hold=L.get("grip_hold"),
                           truth_held=L.get("truth_held"), dx=p["dx"], dy=p["dy"], dz=p["dz"], dyaw=p["dyaw"],
                           session=sess.name, sim=bool(S.get("sim"))))
        if (i + 1) % 20 == 0 or i + 1 == n: print(f"{i + 1}/{n} trials  {time.time() - t0:.0f}s", flush=True)

    assert np.isfinite(F_d.astype(np.float32)).all()
    vm = valid[:, None, :] & cam_valid[:, :, None]
    empty = (np.abs(F_d.astype(np.float32)).sum(-1) == 0) & vm
    print(f"valid frames {int(vm.sum())}, of which without a video frame (camera drop) {int(empty.sum())}")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(index).to_csv(out / "index.csv", index=False); pd.DataFrame(labels).to_csv(out / "labels_live.csv", index=False)
    arrays = dict(dino_b14=F_d, resnet18=F_r, cam_valid=cam_valid, valid=valid, frame_idx=fi, state=st, action=ac,
                  state_sim=st_s, action_sim=ac_s)
    for k, v in arrays.items(): np.save(out / f"{k}.npy", v)
    if samples:
        from PIL import Image
        sheet = Image.new("RGB", (2 * 226, len(samples) * 226), (30, 30, 30))
        for j, (i, ims) in enumerate(samples.items()):
            for c, im in enumerate(ims): sheet.paste(Image.fromarray(im), (c * 226, j * 226))
        sheet.save(out / "check.png")
    import torch, transformers
    man = dict(written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), n_trials=n, cams=CAMS, runs=str(runs),
               sessions=sorted({x[0].name for x in rows}), frames=f"t_close_tick - round(m*{STEP_S}*{FPS}), m=0..{M - 1}",
               state_units="LeRobot so101_follower (deg, gripper 0..100) via session jointmap; *_sim = sim radians",
               label_rule="vision_held (None -> uncertain); stall label + agreement kept as columns",
               preprocessing="identical to features_v2 (selftest passed)",
               versions=dict(torch=torch.__version__, transformers=transformers.__version__),
               arrays_sha256={k: sha(out / f"{k}.npy") for k in arrays}, labels_sha256=sha(out / "labels_live.csv"))
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    lab = pd.DataFrame(labels).label.value_counts().to_dict()
    print(f"wrote {out}: {n} trials, labels {lab}, cameras recorded {dict(zip(CAMS, cam_valid.sum(0).tolist()))}")


if __name__ == "__main__":
    main()
