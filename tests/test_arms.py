"""Tests for the five-arm prediction protocol and its out-of-fold generation.

The point of these tests is the split geometry, not predictive accuracy: a
cross-fitted table is only usable if every scored row was scored by a model that
never saw its participant, and if the fold direction cannot silently invert.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hrguard import arms
from tests import synth


class TestLearnerIsFixed(unittest.TestCase):
    def test_pipeline_is_the_frozen_learner(self):
        pipe = arms.make_pipeline()
        names = [n for n, _ in pipe.steps]
        self.assertEqual(names, ["simpleimputer", "standardscaler", "logisticregression"])
        lr = pipe.steps[-1][1]
        self.assertEqual(lr.C, 1.0)
        self.assertEqual(lr.class_weight, "balanced")
        self.assertEqual(lr.max_iter, 2000)
        self.assertEqual(lr.random_state, arms.PILOT_SEED)
        self.assertFalse(hasattr(pipe, "best_params_"))
        self.assertFalse(hasattr(pipe, "cv_results_"))

    def test_no_search_object_is_imported(self):
        src = (Path(arms.__file__)).read_text(encoding="utf-8")
        for forbidden in ("GridSearchCV", "RandomSearchCV", "BayesSearchCV",
                          "HalvingGridSearch", "optuna"):
            self.assertNotIn(forbidden, src)


class TestPairsAndEpisodes(unittest.TestCase):
    def setUp(self):
        self.u, self.f = synth.window_grid()

    def test_pair_needs_exact_lead_neighbour(self):
        pairs = arms.build_pairs(self.f)
        n_sess = self.f.groupby(["participant", "session"]).ngroups
        # the last LEAD_MS/STRIDE_MS windows of a session have no +10 s partner
        lost = n_sess * (arms.LEAD_MS // arms.STRIDE_MS)
        self.assertEqual(len(pairs), len(self.f) - lost)
        steps = (pairs.t_start - pairs.h_start).unique()
        self.assertEqual(list(steps), [arms.LEAD_MS])

    def test_episode_runs_merge_and_boundaries_split(self):
        ep = arms.pair_episode_ids(self.u)
        bad = ep[ep.episode_id >= 0]
        self.assertGreater(len(bad), 0)
        for (pid, sess, eid), g in bad.groupby(["participant", "session", "episode_id"]):
            st = np.sort(g.start_ms.to_numpy())
            self.assertTrue((np.diff(st) == arms.STRIDE_MS).all(),
                            f"{pid}/{sess}/{eid} is not contiguous on the 2 s grid")

    def test_episodes_never_span_a_session(self):
        ep = arms.pair_episode_ids(self.u)
        spans = ep[ep.episode_id >= 0].groupby("episode_id")[["participant", "session"]].nunique()
        self.assertEqual(int(spans.max().max()), 1)

    def test_onset_requires_reliable_history(self):
        pairs = arms.assign_pair_episodes(arms.build_pairs(self.f), self.u)
        events = arms.onset_episodes(pairs, self.u)
        self.assertGreater(len(events), 0)
        look = pairs.set_index(["participant", "session", "t_start"])
        for r in events.itertuples():
            h = look.loc[(r.participant, r.session, r.t_start)]
            self.assertFalse(bool(h.h_unreliable),
                             "an episode with unreliable history is not an onset")

    def test_participant_hours_from_grid(self):
        h = arms.participant_hours(self.u)
        g = self.u.groupby(["participant", "session"]).start_ms.agg(["min", "max"])
        for (pid, _s), r in g.iterrows():
            expect = (int(r["max"] - r["min"]) + arms.WINDOW_MS) / 3.6e6
            self.assertGreaterEqual(h[pid] + 1e-12, expect)


class TestSanitize(unittest.TestCase):
    def test_nan_becomes_column_minimum_not_best(self):
        s = np.array([0.1, np.nan, 0.9, 0.3])
        out = arms.sanitize(s)
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(out[1], 0.1)
        self.assertEqual(out[2], 0.9)

    def test_idempotent(self):
        s = np.array([0.4, np.nan, 0.2])
        self.assertTrue(np.array_equal(arms.sanitize(arms.sanitize(s)), arms.sanitize(s)))


class TestCrossFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        u, f = synth.window_grid()
        cls.u, cls.f = u, f
        cls.res = arms.cross_fit(f, u, n_splits=3)

    def test_folds_partition_the_onset_population(self):
        oof = self.res["oof"]
        self.assertEqual(sorted(oof.fold.unique()), [0, 1, 2])
        self.assertEqual(int(oof.groupby("fold").size().sum()), len(oof))

    def test_no_participant_is_scored_by_its_own_fold(self):
        for fr in self.res["folds"]:
            self.assertFalse(set(fr["train_subjects"]) & set(fr["test_subjects"]))
            self.assertLessEqual(len(fr["test_subjects"]), 4)

    def test_every_onset_row_has_exactly_one_score_per_arm(self):
        oof = self.res["oof"]
        for a in arms.ARMS:
            col = f"score_{a}"
            self.assertIn(col, oof.columns)
            self.assertTrue(np.isfinite(oof[col].to_numpy()).all(), f"{a} has a missing score")

    def test_oof_rows_are_all_history_reliable(self):
        self.assertFalse(bool(self.res["oof"].h_unreliable.any()))

    def test_best_rule_is_chosen_on_training_rows_only(self):
        rules = self.res["b1_rules"]
        self.assertEqual(len(rules), 3)
        for name, r in rules.items():
            self.assertIn(r["rule"], arms.RULE_NAMES)
            fi = int(name.split("_")[1])
            self.assertEqual(sorted(r["train_subjects"]),
                             sorted(self.res["folds"][fi]["train_subjects"]))
            self.assertEqual(r["n_train"], self.res["folds"][fi]["n_train"])

    def test_b0_is_constant_by_construction(self):
        self.assertTrue(np.array_equal(self.res["oof"].score_B0_persistence.to_numpy(),
                                       np.zeros(len(self.res["oof"]))))

    def test_random_arm_is_reproducible(self):
        res2 = arms.cross_fit(self.f, self.u, n_splits=3)
        self.assertTrue(np.array_equal(self.res["oof"].score_R_random.to_numpy(),
                                       res2["oof"].score_R_random.to_numpy()))

    def test_coefficients_cover_fold_and_arm(self):
        co = self.res["coefficients"]
        self.assertEqual(sorted(co), ["M1_hr_acc", "M2_plus_ppg"])
        for tag, per in co.items():
            self.assertEqual(len(per), 3)
            cols = arms.M1_COLS if tag == "M1_hr_acc" else arms.M2_COLS
            for fi, rec in per.items():
                self.assertEqual(set(rec["coefficients"]), set(cols))

    def test_held_out_participant_is_refused(self):
        u, f = synth.window_grid()
        f = f.copy()
        f.loc[f.participant == "P01", "participant"] = "P08"   # held-out
        with self.assertRaises(PermissionError):
            arms.cross_fit(f, u, n_splits=3)


if __name__ == "__main__":
    unittest.main()
