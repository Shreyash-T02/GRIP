"""Tests for the W3 scripts (synthetic data only: no internal close, no label is read).

  hardware/.venv-lr/bin/python -m unittest discover -s worldmodel/tests -p "test_w3.py"
"""
import json, sys, tempfile, unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "pipeline"))
import evaluate as E  # noqa: E402
import guard  # noqa: E402
import imagine as I  # noqa: E402


def synth(n=300, signal="seq", seed=0):
    r = np.random.default_rng(seed); y = (r.random(n) < 0.6).astype(float)
    groups = np.array([f"g{i % 30:02d}" for i in range(n)]); gid = np.array([int(g[1:]) for g in groups]); folds = gid % 5
    Xd = r.normal(size=(n, 20)); Xs = r.normal(size=(n, 2, 4, 8))
    if signal == "seq": Xs[:, :, -1, 0] += 2.0 * (2 * y[:, None] - 1)
    if signal == "direct": Xd[:, 0] += 2.0 * (2 * y - 1)
    return Xd, Xs, y, folds, groups


def auroc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p)


class TestEvaluator(unittest.TestCase):
    def test_m3_finds_signal_in_imagined_sequence(self):
        Xd, Xs, y, f, g = synth(signal="seq")
        p3, _, _ = E.fit_predict("M3", Xd, Xs, y, f, g, seeds=1, dev="cpu")
        p1, _, _ = E.fit_predict("M1", Xd, None, y, f, g, seeds=1, dev="cpu")
        self.assertGreater(auroc(y, p3), 0.9); self.assertLess(auroc(y, p1), 0.65)

    def test_m2_uses_mean_imagined_features(self):
        Xd, Xs, y, f, g = synth(signal="seq")
        p2, _, _ = E.fit_predict("M2", np.concatenate([Xd, Xs.mean((1, 2))], 1), None, y, f, g, seeds=1, dev="cpu")
        self.assertGreater(auroc(y, p2), 0.8)

    def test_shuffled_labels_near_chance(self):
        Xd, Xs, y, f, g = synth(signal="seq"); ys = np.random.default_rng(1).permutation(y)
        p, _, _ = E.fit_predict("M3", Xd, Xs, ys, f, g, seeds=1, dev="cpu")
        self.assertLess(abs(auroc(ys, p) - 0.5), 0.12)

    def test_no_test_fold_leak(self):
        """Predictions for fold 0 must not change when fold 0's labels change."""
        Xd, Xs, y, f, g = synth(signal="direct")
        p_a, _, t_a = E.fit_predict("M1", Xd, None, y, f, g, seeds=1, dev="cpu")
        y2 = y.copy(); y2[f == 0] = 1 - y2[f == 0]
        p_b, _, t_b = E.fit_predict("M1", Xd, None, y2, f, g, seeds=1, dev="cpu")
        np.testing.assert_allclose(p_a[f == 0], p_b[f == 0], atol=1e-6); np.testing.assert_allclose(t_a[f == 0], t_b[f == 0])
        self.assertFalse(np.allclose(p_a[f == 1], p_b[f == 1], atol=1e-6))

    def test_m4_matches_m3_parameter_count(self):
        d_dir, d_seq = 3114, 3072
        w, target = E.m4_width(d_dir, d_seq); m4 = E.n_params(E.build_net("M4", d_dir, d_seq, w))
        self.assertLess(abs(m4 - target) / target, 0.01)

    def test_m0_is_training_prevalence(self):
        Xd, Xs, y, f, g = synth()
        p, _, _ = E.fit_predict("M0", Xd, None, y, f, g)
        for k in range(5): self.assertAlmostEqual(p[f == k][0], y[f != k].mean())

    def test_threshold_from_inner_val_only(self):
        y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.4, 0.35, 0.9])
        t = E.best_threshold(y, p); self.assertEqual(((p >= t) == y).mean(), 0.75)


class TestImagine(unittest.TestCase):
    def test_donors_are_a_derangement_within_fold(self):
        d = pd.DataFrame(dict(attempt_id=[f"a{i}" for i in range(50)], fold=np.arange(50) % 5))
        don = I.donors(d)
        self.assertTrue((don != np.arange(50)).all()); self.assertTrue((d.fold.values[don] == d.fold.values).all())
        self.assertEqual(sorted(don), list(range(50)))                   # a permutation
        np.testing.assert_array_equal(don, I.donors(d))                  # fixed

    def test_choose_ctx(self):
        class S:
            def n_frames(self): return 1000
        self.assertEqual(I.choose_ctx(S(), 500), 16)
        self.assertEqual(I.choose_ctx(S(), 15 + 6 * 5), 5)              # t_p = 30: first context frame needs the action 6 frames before it
        with self.assertRaises(Exception): I.choose_ctx(S(), 15 + 6)


class TestGuard(unittest.TestCase):
    def test_external_sets_not_guarded(self):
        guard.require_registered({"act19"}, __file__)

    def test_internal_needs_registered_hash(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "x.py"; p.write_text("print(1)\n")
            guard.require_registered({"actS"}, HERE / "imagine.py")                   # registered (amendment 3)
            with self.assertRaises(SystemExit): guard.require_registered({"actS"}, HERE / "fig_wm.py")   # not registered
            # a script outside the repo can never be registered
            with self.assertRaises(Exception): guard.require_registered({"actS"}, p)


if __name__ == "__main__":
    unittest.main()
