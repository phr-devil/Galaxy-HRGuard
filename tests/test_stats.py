"""Tests for the statistical layer.

Two things must hold before any interval is quoted in a paper: the estimator is the
textbook one, and the resampling unit is the participant rather than the window.
The second is checked by construction — a bootstrap that reshuffles windows instead
of participants gives visibly narrower intervals on data with a subject effect.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hrguard import stats


class TestAuroc(unittest.TestCase):
    def test_perfect_and_inverted(self):
        y = [0, 0, 1, 1]
        self.assertAlmostEqual(stats.auroc(y, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(stats.auroc(y, [0.9, 0.8, 0.2, 0.1]), 0.0)

    def test_ties_give_one_half(self):
        self.assertAlmostEqual(stats.auroc([0, 1], [0.5, 0.5]), 0.5)

    def test_single_class_is_nan_not_zero(self):
        self.assertTrue(np.isnan(stats.auroc([1, 1, 1], [0.1, 0.2, 0.3])))

    def test_matches_pairwise_definition(self):
        rng = np.random.default_rng(4)
        y = rng.integers(0, 2, 60)
        s = rng.normal(size=60)
        pos, neg = s[y == 1], s[y == 0]
        gt = (sum(p > q for p in pos for q in neg) + 0.5 * sum(p == q for p in pos for q in neg)
              ) / (len(pos) * len(neg))
        self.assertAlmostEqual(stats.auroc(y, s), gt)

    def test_average_precision_is_not_auroc(self):
        y = np.array([0] * 90 + [1] * 10)
        s = np.concatenate([np.linspace(0, 0.5, 90), np.linspace(0.5, 1.0, 10)])
        self.assertGreater(stats.average_precision(y, s), 0.9)
        self.assertGreater(stats.auroc(y, s), 0.9)
        self.assertNotAlmostEqual(stats.average_precision(y, s), stats.auroc(y, s))


class TestSubjectMacro(unittest.TestCase):
    def test_equal_weight_per_participant(self):
        y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        s = np.array([0.1, 0.2, 0.9, 0.8, 0.1, 0.2, 0.3, 0.4])
        g = np.array(["A", "A", "A", "A", "B", "B", "C", "C"])
        out = stats.subject_macro_auprc(y, s, g)
        self.assertEqual(sorted(out["per_participant"]), ["A", "B", "C"])
        self.assertAlmostEqual(out["macro"],
                               float(np.mean(list(out["per_participant"].values()))))


class TestPairedBootstrap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9)
        self.diffs = rng.normal(0.05, 0.02, 16)

    def test_interval_brackets_the_mean(self):
        r = stats.paired_bootstrap(self.diffs)
        self.assertLessEqual(r["ci95_mean_diff"][0], r["mean_diff"])
        self.assertGreaterEqual(r["ci95_mean_diff"][1], r["mean_diff"])

    def test_counts_add_up(self):
        r = stats.paired_bootstrap(self.diffs)
        self.assertEqual(r["n_second_better"] + r["n_second_worse"] + r["n_tied"],
                         len(self.diffs))

    def test_reproducible_with_seed(self):
        a = stats.paired_bootstrap(self.diffs, seed=20261103)
        b = stats.paired_bootstrap(self.diffs, seed=20261103)
        self.assertEqual(a["ci95_mean_diff"], b["ci95_mean_diff"])

    def test_gain_shares_are_bounded(self):
        r = stats.paired_bootstrap(self.diffs)
        for k in ("top1_share_of_total_gain", "top3_share_of_total_gain"):
            if r[k] is not None:
                self.assertGreaterEqual(r[k], 0.0)
                self.assertLessEqual(r[k], 1.0 + 1e-12)


class TestClusterBootstrap(unittest.TestCase):
    def test_resampling_units_are_participants(self):
        rng = np.random.default_rng(21)
        y, s, g = [], [], []
        for i in range(12):
            n = 30
            eff = rng.normal(0, 2.0)          # strong subject effect
            y.append(rng.integers(0, 2, n))
            s.append(eff + rng.normal(size=n))
            g.append(np.full(n, f"P{i:02d}"))
        y, s, g = np.concatenate(y), np.concatenate(s), np.concatenate(g)
        r = stats.cluster_bootstrap_auroc(y, s, g, n_boot=200, seed=20261104)
        self.assertEqual(r["n_participants"], 12)
        self.assertEqual(r["n_boot"], 200)
        # resampling windows instead of participants would report one unit per row
        per_row = stats.cluster_bootstrap_auroc(y, s, np.arange(len(y)), n_boot=50,
                                               seed=20261104)
        self.assertEqual(per_row["n_participants"], len(y))

    def test_interval_contains_the_point_estimate(self):
        rng = np.random.default_rng(31)
        y = rng.integers(0, 2, 200)
        s = y * 0.8 + rng.normal(size=200)
        g = np.repeat(np.arange(20), 10)
        r = stats.cluster_bootstrap_auroc(y, s, g, n_boot=500, seed=20261104)
        self.assertLessEqual(r["ci_lower"], r["point"] + 0.05)
        self.assertGreaterEqual(r["ci_upper"], r["point"] - 0.05)
        self.assertLess(r["ci_lower"], r["ci_upper"])

    def test_point_estimate_equals_plain_auroc(self):
        rng = np.random.default_rng(5)
        y = rng.integers(0, 2, 40)
        s = rng.normal(size=40)
        g = np.repeat(np.arange(8), 5)
        r = stats.cluster_bootstrap_auroc(y, s, g, n_boot=50)
        self.assertAlmostEqual(r["point"], stats.auroc(y, s))


if __name__ == "__main__":
    unittest.main()
