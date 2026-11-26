"""EXEC-1 Phase B previews: camera-choice sheets, model-input crops, side-by-side clips, position-group scene sheets.

Preview attempts are drawn (seed 467) from episodes LATE in the label order (label_rank >= 300) so the
pilot / first labeling clips are not seen in advance. Outcome triage info is never shown.
Usage: python preview.py camera   |   python preview.py groups <camera>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, av
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).parent))
import grip_video as g

ROOT = Path.home() / "grip"; OUT = ROOT / "annotations/previews"; OUT.mkdir(parents=True, exist_ok=True)
FPS = 30


def model_crop(img):
    """Current FINAL-2 preprocessing candidate: short side -> 256 (bilinear, antialias), center crop 224."""
    im = Image.fromarray(img); w, h = im.size; s = 256 / min(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.BILINEAR, reducing_gap=None)
    W, H = im.size; l, t = (W - 224) // 2, (H - 224) // 2
    return im.crop((l, t, l + 224, t + 224))


def pad_square(img):
    """Fallback candidate: pad to square (black), resize to 224."""
    h, w, _ = img.shape; S = max(h, w); c = np.zeros((S, S, 3), np.uint8)
    c[(S - h) // 2:(S - h) // 2 + h, (S - w) // 2:(S - w) // 2 + w] = img
    return Image.fromarray(c).resize((224, 224), Image.BILINEAR)


def label(im, text):
    d = ImageDraw.Draw(im); d.rectangle((0, 0, 8 * len(text) + 8, 16), fill=(0, 0, 0)); d.text((4, 2), text, fill=(255, 255, 0))
    return im


def camera_previews():
    a = pd.read_csv(ROOT / "annotations/alkatt_attempts.csv")
    pool = a[(a.label_rank >= 300) & (a.attempt_k == 0) & ~a.window_truncated]
    pick = pd.concat([grp.sample(2, random_state=467) for _, grp in pool.groupby("set")])
    sheets, crops = [], []
    for n, r in enumerate(pick.itertuples()):
        tc, t0 = r.t_close, r.t0
        times = [("t0", t0), ("t_close", tc), ("+1s", tc + FPS), ("+2s", tc + 2 * FPS), ("+3s", tc + 3 * FPS)]
        times = [(nm, min(f, r.ep_len - 1)) for nm, f in times]
        rows, crow = [], []
        for cam in g.CAMS:
            fr = g.frames(r.set, cam, r.episode_index, [f for _, f in times])
            row = [label(Image.fromarray(fr[f]).resize((320, 240)), f"{cam} {nm}") for nm, f in times]
            rows.append(row)
            crow += [label(model_crop(fr[t0]), f"{cam} crop"), label(pad_square(fr[t0]), f"{cam} pad")]
        sheet = Image.new("RGB", (320 * 5, 240 * 3))
        for i, row in enumerate(rows):
            for j, im in enumerate(row): sheet.paste(im, (320 * j, 240 * i))
        sheet.save(OUT / f"cam_sheet_{n:02d}.jpg", quality=85)
        cs = Image.new("RGB", (224 * 6, 224))
        for j, im in enumerate(crow): cs.paste(im, (224 * j, 0))
        cs.save(OUT / f"cam_crops_{n:02d}.jpg", quality=90)
        # side-by-side clip: 3 cameras at half size, t0 .. t_close+4s
        f1 = min(tc + 4 * FPS, r.ep_len - 1)
        clips = [g.clip(r.set, cam, r.episode_index, t0, f1) for cam in g.CAMS]
        with av.open(str(OUT / f"cam_clip_{n:02d}.mp4"), "w") as o:
            st = o.add_stream("libx264", rate=FPS); st.width, st.height, st.pix_fmt = 960, 240, "yuv420p"
            for f in range(t0, f1 + 1):
                im = Image.new("RGB", (960, 240))
                for j, c in enumerate(clips):
                    im.paste(label(Image.fromarray(c[f]).resize((320, 240)),
                                   f"{g.CAMS[j]} {'PRE' if f <= tc else 'post'} {(f - tc) / FPS:+.1f}s"), (320 * j, 0))
                for p in st.encode(av.VideoFrame.from_image(im)): o.mux(p)
            for p in st.encode(): o.mux(p)
        print("preview", n, r.attempt_id, flush=True)
    pick[["attempt_id", "set", "episode_index", "t0", "t_close"]].to_csv(OUT / "camera_preview_attempts.csv", index=False)


def group_sheets(cam):
    """Scene at episode start (frame 0) for the first episode of each block, side by side for each set pair."""
    for ref, oth in [("actS", "smolS"), ("actU", "act100U")]:
        sheet = Image.new("RGB", (2 * 320 + 60, 13 * 240))
        d = ImageDraw.Draw(sheet)
        for b in range(13):
            for j, s in enumerate((ref, oth)):
                ep = b * 10
                # frame ~1 s after start: cube placed, arm at rest
                im = Image.fromarray(g.frames(s, cam, ep, [30])[30]).resize((320, 240))
                sheet.paste(label(im, f"{s} ep{ep}"), (60 + 320 * j, 240 * b))
            d.text((5, 240 * b + 110), f"{'S' if ref == 'actS' else 'U'}{b + 1:02d}", fill=(255, 255, 255))
        sheet.save(OUT / f"group_sheet_{ref}_{oth}_{cam}.jpg", quality=85)
        print("group sheet", ref, oth)


if __name__ == "__main__":
    camera_previews() if sys.argv[1] == "camera" else group_sheets(sys.argv[2])
