"""Frame access for pinned LeRobot v3 Alkatt sets (PyAV, AV1 via dav1d). Shared by preview / label / feature scripts."""
from functools import lru_cache
from pathlib import Path
import glob
import av, numpy as np, pandas as pd

ROOT = Path.home() / "grip"
DIRS = {"actS": "actS@66357121", "smolS": "smolS@62060f74", "actU": "actU@4e9ee1d7", "act100U": "act100U@ae35c314"}
_EXTRA = ROOT / "datasets" / "extra_dirs.json"      # optional: more pinned sets (external test, pipeline/external_v2.py)
if _EXTRA.exists():
    import json as _json; DIRS.update(_json.loads(_EXTRA.read_text()))
CAMS = ["camera1", "camera2", "camera3"]
FPS = 30


@lru_cache(maxsize=None)
def episodes(set_):
    d = ROOT / "datasets" / DIRS[set_]
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(d / "meta/episodes/chunk-000/*.parquet")))]).set_index("episode_index")


def video_path(set_, cam, ep):
    e = episodes(set_).loc[ep]
    k = f"videos/observation.images.{cam}"
    p = ROOT / "datasets" / DIRS[set_] / k.replace("videos/", "videos/") / f"chunk-{int(e[k + '/chunk_index']):03d}/file-{int(e[k + '/file_index']):03d}.mp4"
    return p, float(e[k + "/from_timestamp"])


def frames(set_, cam, ep, frame_idxs):
    """Return {frame_idx: HxWx3 uint8 RGB} for episode-relative frame indices (nearest decoded frame by pts)."""
    p, t_off = video_path(set_, cam, ep)
    want = sorted(set(int(i) for i in frame_idxs))
    targets = {i: t_off + i / FPS for i in want}
    out = {}
    with av.open(str(p)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        tb = s.time_base
        c.seek(int(max(0.0, targets[want[0]] - 0.5) / tb), stream=s, backward=True, any_frame=False)
        j = 0
        prev = None
        for fr in c.decode(s):
            t = float(fr.pts * tb)
            while j < len(want) and t >= targets[want[j]] - 0.5 / FPS:
                out[want[j]] = fr.to_ndarray(format="rgb24")
                j += 1
            if j >= len(want):
                break
            prev = fr
    missing = [i for i in want if i not in out]
    assert not missing, f"frames not decoded {set_} {cam} ep{ep}: {missing[:5]}"
    return out


def clip(set_, cam, ep, f0, f1, step=1):
    return frames(set_, cam, ep, range(f0, f1 + 1, step))
