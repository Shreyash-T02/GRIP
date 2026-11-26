"""EXEC-1 Phase B: write configs/sources.json (full SHAs, license, card hash, per-file sha256, episode/frame counts, schema check)."""
import hashlib, json, time
from pathlib import Path
import pandas as pd, glob
import sys; sys.path.insert(0, str(Path(__file__).parent))
import grip_video as g

ROOT = Path.home() / "grip"
REPO = {"actS": "eval_act_so101_CubeToBowl_ASN_FORMAL_SEEN_POSITIONS_20251120",
        "smolS": "eval_smolvla_so101_CubeToBowl_ASN_FORMAL_SEEN_POSITIONS_20251120",
        "actU": "eval_act_so101_CubeToBowl_ASN_FORMAL_UNSEEN_POSITIONS_20251121",
        "act100U": "eval_act_100k_so101_CubeToBowl_ASN_FORMAL_UNSEEN_POSITIONS_20251121"}
POLICY = {"actS": "ACT", "smolS": "SmolVLA", "actU": "ACT", "act100U": "ACT (100k steps)"}
NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


out = dict(written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), sources={})
for k, repo in REPO.items():
    d = ROOT / "datasets" / g.DIRS[k]
    info = json.loads((d / "meta/info.json").read_text())
    card = (d / "README.md").read_text()
    lic = [l.split(":", 1)[1].strip() for l in card.splitlines() if l.startswith("license:")]
    sha = (d / ".cache/huggingface/download/meta/info.json.metadata").read_text().split()[0]
    files = sorted(p for p in d.rglob("*") if p.is_file() and ".cache" not in p.parts)
    data = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "timestamp"]) for f in sorted(glob.glob(str(d / "data/*/*.parquet")))])
    eps = g.episodes(k)
    lens = data.groupby("episode_index").size()
    checks = dict(
        schema_names_ok=info["features"]["action"]["names"] == NAMES == info["features"]["observation.state"]["names"],
        episodes_meta=int(len(eps)), episodes_data=int(lens.size), frames_data=int(len(data)),
        frames_info=info["total_frames"], episodes_info=info["total_episodes"],
        lengths_match_meta=bool((eps.length.sort_index().values == lens.sort_index().values).all()),
        frame_index_contiguous=bool(data.groupby("episode_index").frame_index.apply(lambda x: (x.values == range(len(x))).all()).all()),
        timestamp_eq_frame_over_fps=bool(((data.timestamp - data.frame_index / info["fps"]).abs() < 1e-3).all()),
        video_span_eq_length=bool(all(
            abs((eps[f"videos/observation.images.{c}/to_timestamp"] - eps[f"videos/observation.images.{c}/from_timestamp"]) * info["fps"] - eps.length).max() < 1.01
            for c in g.CAMS)),
    )
    out["sources"][k] = dict(repo=f"Alkatt/{repo}", revision=sha, policy=POLICY[k],
                             positions="seen" if k.endswith("S") else "unseen",
                             license_card=lic, card_sha256=sha256(d / "README.md"),
                             fps=info["fps"], robot_type=info["robot_type"], codebase_version=info["codebase_version"],
                             local_dir=str(d), checks=checks,
                             files={str(p.relative_to(d)): dict(bytes=p.stat().st_size, sha256=sha256(p)) for p in files})
    print(k, sha[:8], lic, {c: v for c, v in checks.items()}, len(files), "files", flush=True)
(ROOT / "configs").mkdir(exist_ok=True)
(ROOT / "configs/sources.json").write_text(json.dumps(out, indent=1))
