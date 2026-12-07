"""Tests for worldmodel/data.py (Part B W1). No GPU, no world model needed.

  hardware/.venv-lr/bin/python -m unittest discover -s worldmodel/tests -p "test_*.py"

Synthetic source: frame t has every pixel = t % 256 and action row t = [t, t+0.1, ...], so any index error is visible.
Real-data checks (skipped if the Alkatt datasets are missing): actions equal the raw parquet at the documented
indices, frames equal grip_video at those indices after the tokenizer's resize, and the converted action ranges
fall inside the world model's q01/q99 for (almost) all steps.
"""
import sys, unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data as D  # noqa: E402

Q01, Q99 = np.full(6, -500, np.float32), np.full(6, 500, np.float32)     # wide stats for the synthetic source


class FakeSource:
    def __init__(self, n=400, hw=(48, 64)):
        self.n, self.hw = n, hw
        self.A = (np.arange(n)[:, None] + np.arange(6)[None] * 0.1).astype(np.float32)

    def n_frames(self): return self.n

    def actions(self, idx): return self.A[np.asarray(idx, int)]

    def frames(self, cam, idx):
        return np.stack([np.full((*self.hw, 3), int(i) % 256, np.uint8) for i in idx])


def inv(actions_norm):
    """normalised model-convention actions -> LeRobot degrees (synthetic stats)."""
    return D.from_wm_convention((actions_norm + 1) / 2 * (Q99 - Q01) + Q01)


class Timing(unittest.TestCase):
    def test_grid(self):
        t = D.timing(200, ctx=16, gen=10)
        self.assertEqual(t.t_p, 200 - 15)
        self.assertEqual(t.ctx_idx[-1], t.t_p)
        self.assertEqual(len(t.ctx_idx), 16); self.assertEqual(len(t.fut_idx), 10)
        self.assertTrue((np.diff(t.seq) == 6).all(), "5 Hz = 30 Hz stride 6")
        self.assertEqual(t.fut_idx[0], t.t_p + 6)
        self.assertEqual(t.act_idx, tuple(i - 6 for i in t.seq), "frame k <- action of frame k-1")

    def test_cap(self):
        with self.assertRaises(ValueError): D.timing(200, act_end_after_close=16)
        self.assertEqual(D.timing(200, act_end_after_close=0).t_act_end, 200)


class Build(unittest.TestCase):
    def setUp(self): self.src = FakeSource()

    def b(self, **kw):
        kw.setdefault("stats", (Q01, Q99)); return D.build(self.src, 200, cams=("top",), **kw)

    def test_shapes_and_resize(self):
        s = self.b()
        self.assertEqual(s["frames"].shape, (1, 16, 240, 320, 3)); self.assertEqual(s["frames"].dtype, np.uint8)
        self.assertEqual(s["actions"].shape, (26, 6))
        self.assertNotIn("eval_future", s)

    def test_context_frames_are_at_ctx_idx(self):
        s = self.b(); t = s["timing"]
        self.assertEqual([int(f[0, 0, 0]) for f in s["frames"][0]], [i % 256 for i in t.ctx_idx])
        self.assertLessEqual(max(t.ctx_idx), t.t_p)

    def test_action_alignment_and_cutoff(self):
        s = self.b(); t = s["timing"]; real = s["act_real"]
        got = inv(s["actions"][real])
        np.testing.assert_allclose(got, self.src.A[np.asarray(t.act_idx)[real]], atol=1e-3)
        self.assertTrue((np.asarray(t.act_idx)[real] <= t.t_act_end).all())
        self.assertTrue((np.asarray(t.act_idx)[~real] > t.t_act_end).all())
        # default cutoff t_close + 15 = t_p + 30: future frames 1..6 get real actions, 7..10 are filled
        self.assertEqual(int(real.sum()), 16 + 6)
        self.assertTrue(np.isnan(s["actions_raw"][~real]).all())

    def test_fill_hold_and_zero(self):
        s = self.b(fill="hold"); real = s["act_real"]
        self.assertTrue((s["actions"][~real] == s["actions"][real][-1]).all())
        z = self.b(fill="zero"); self.assertTrue((z["actions"][~z["act_real"]] == 0).all())
        with self.assertRaises(ValueError): self.b(fill="future")

    def test_no_future_leak_into_inputs(self):
        """Changing anything after the cutoff (actions) or after t_p (frames) must not change the model inputs."""
        s1 = self.b()
        t = s1["timing"]
        self.src.A[t.t_act_end + 1:] += 1000
        orig = self.src.frames
        self.src.frames = lambda cam, idx: np.stack([f if i <= t.t_p else 255 - f for f, i in zip(orig(cam, idx), idx)])
        s2 = self.b()
        np.testing.assert_array_equal(s1["actions"], s2["actions"]); np.testing.assert_array_equal(s1["frames"], s2["frames"])

    def test_earlier_cutoff_uses_fewer_actions(self):
        self.assertEqual(int(self.b(act_end_after_close=0)["act_real"].sum()), 16 + 3)
        self.assertEqual(int(self.b(act_end_after_close=-15)["act_real"].sum()), 17, "cutoff at t_p: context + the action at t_p itself")

    def test_eval_future_is_separate(self):
        s = self.b(eval_future=True); t = s["timing"]
        self.assertEqual(s["eval_future"].shape, (1, 10, 240, 320, 3))
        self.assertEqual([int(f[0, 0, 0]) for f in s["eval_future"][0]], [i % 256 for i in t.fut_idx])
        self.assertEqual(s["frames"].shape[1], 16)

    def test_not_enough_data(self):
        with self.assertRaises(D.NotEnoughData): D.build(FakeSource(), 50, cams=("top",), stats=(Q01, Q99))
        with self.assertRaises(D.NotEnoughData): D.build(FakeSource(n=210), 200, cams=("top",), stats=(Q01, Q99))
        with self.assertRaises(D.NotEnoughData): D.build(FakeSource(n=230), 200, cams=("top",), stats=(Q01, Q99), eval_future=True)

    def test_assert_causal_catches_tampering(self):
        s = self.b()
        bad = dict(s, act_real=np.ones_like(s["act_real"]))
        with self.assertRaises(AssertionError): D.assert_causal(bad)
        bad = dict(s, frames=np.concatenate([s["frames"], s["frames"][:, :1]], 1))
        with self.assertRaises(AssertionError): D.assert_causal(bad)
        with self.assertRaises(AssertionError): D.assert_causal(dict(s, label=1))


class Convention(unittest.TestCase):
    def test_roundtrip_and_formula(self):
        a = np.array([[10, 20, 30, 40, 50, 60]], np.float32)
        np.testing.assert_allclose(D.to_wm_convention(a), [[10, 70, 120, 40, 50, 60]])
        np.testing.assert_allclose(D.from_wm_convention(D.to_wm_convention(a)), a)

    def test_normalise(self):
        q01, q99 = np.zeros(6, np.float32), np.full(6, 10, np.float32)
        x, c = D.normalise(np.array([[0, 5, 10, 20, -10, 5]], np.float32), q01, q99)
        np.testing.assert_allclose(x, [[-1, 0, 1, 1, -1, 0]]); self.assertAlmostEqual(c, 2 / 6)


def _alkatt_available():
    try: return len(D.alkatt_closes()) > 0 and (D.ROOT / "datasets").exists()
    except Exception: return False


@unittest.skipUnless(_alkatt_available(), "Alkatt datasets not on this machine")
class Alkatt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = D.alkatt_closes()
        cls.rows = list(d.sample(6, random_state=467).itertuples())
        cls.stats = D.action_stats()

    def test_actions_match_parquet(self):
        import pandas as pd, glob
        checked = 0
        for r in self.rows[:4]:
            src = D.AlkattSource(r.set, r.episode_index)
            try: s = D.build(src, r.t_close, cams=("top",), stats=self.stats)
            except D.NotEnoughData: continue
            t = s["timing"]
            raw = None
            for f in sorted(glob.glob(str(D.ROOT / "datasets" / src.gv.DIRS[r.set] / "data/*/*.parquet"))):
                q = pd.read_parquet(f, columns=["episode_index", "frame_index", "action"])
                q = q[q.episode_index == r.episode_index]
                if len(q): raw = q.set_index("frame_index").action; break
            want = np.stack([raw.loc[i] for i in np.asarray(t.act_idx)[s["act_real"]]])
            np.testing.assert_allclose(s["actions_raw"][s["act_real"]], want, atol=1e-5, err_msg=r.attempt_id)
            checked += 1
        self.assertGreater(checked, 0, "no close had enough data")

    def test_frames_match_loader(self):
        import cv2
        r = self.rows[0]; src = D.AlkattSource(r.set, r.episode_index)
        s = D.build(src, r.t_close, cams=("top", "side"), stats=self.stats)
        t = s["timing"]
        for ci, cam in enumerate(("camera1", "camera2")):
            got = src.gv.frames(r.set, cam, r.episode_index, [t.t_p])[t.t_p]
            ref = cv2.resize(got, (320, 240), interpolation=cv2.INTER_LINEAR)      # = Visionary TokenizerPreprocessor
            np.testing.assert_array_equal(s["frames"][ci, -1], ref)

    def test_action_ranges_in_model_stats(self):
        clipped, n = [], 0
        for r in self.rows:
            try: s = D.build(D.AlkattSource(r.set, r.episode_index), r.t_close, cams=("top",), stats=self.stats)
            except D.NotEnoughData: continue
            clipped.append(s["frac_clipped"]); n += 1
            self.assertTrue((np.abs(s["actions"]) <= 1).all())
        self.assertGreater(n, 0)
        self.assertLess(np.mean(clipped), 0.02, f"converted actions should sit inside q01/q99, got {np.mean(clipped):.3f}")


if __name__ == "__main__":
    unittest.main()
