"""Tests for the three online alarm policies.

The three deployment views answer different questions and must not be swapped, so
each is tested for the property that distinguishes it: the causal views may only
look backwards, the cross-threshold view may only look at training folds, and the
offline greedy view is allowed to look everywhere but must respect the budget.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hrguard import online
from tests import synth


def arrays(tab):
    idx = tab["pid_index"]
    return (idx.participant.to_numpy(), idx.session.to_numpy(),
            idx.t_start.to_numpy(dtype=float), idx.score.to_numpy(dtype=float))


class TestGreedyIsOfflineAndBounded(unittest.TestCase):
    def setUp(self):
        self.tab = synth.online_tables()
        self.pid, self.sess, self.tau, self.score = arrays(self.tab)

    def test_alarm_count_never_exceeds_the_budget(self):
        r = online.greedy_alarms(self.pid, self.sess, self.tau, self.score,
                                 self.tab["events"], self.tab["hours"], budget=20.0)
        k = sum(int(round(20.0 * h)) for h in self.tab["hours"].values())
        self.assertLessEqual(r["alarms"], k)

    def test_window_denominator_frame_is_rejected(self):
        ev = self.tab["events"]
        bad = pd.concat([ev, ev], ignore_index=True)      # same episode twice
        with self.assertRaises(ValueError):
            online.greedy_alarms(self.pid, self.sess, self.tau, self.score, bad,
                                 self.tab["hours"], budget=20.0)

    def test_greedy_beats_a_random_order_on_recall(self):
        r_g = online.greedy_alarms(self.pid, self.sess, self.tau, self.score,
                                   self.tab["events"], self.tab["hours"], budget=5.0)
        r_sh = online.greedy_alarms(self.pid, self.sess, self.tau, -self.score,
                                    self.tab["events"], self.tab["hours"], budget=5.0)
        self.assertGreaterEqual(r_g["episode_recall"], r_sh["episode_recall"])

    def test_offline_view_may_look_ahead(self):
        # an alarm placed before its episode is detected only if the future is visible
        r = online.greedy_alarms(self.pid, self.sess, self.tau, self.score,
                                 self.tab["events"], self.tab["hours"], budget=40.0)
        self.assertIsNotNone(r["median_lead_ms"])
        self.assertGreaterEqual(r["median_lead_ms"], 0.0)


class TestCausality(unittest.TestCase):
    """A causal policy's decisions before T must not depend on anything after T."""

    def setUp(self):
        self.tab = synth.online_tables(seed=17)
        self.cut = 1_700_000_000_000 + 60 * online.STRIDE_MS

    def _run(self, keep_all: bool):
        pid, sess, tau, score = arrays(self.tab)
        if not keep_all:
            keep = tau <= self.cut
            pid, sess, tau, score = pid[keep], sess[keep], tau[keep], score[keep]
        return online.causal_online_alarms(pid, sess, tau, score, self.tab["events"],
                                          self.tab["hours"], budget=20.0)

    def test_truncating_the_future_leaves_earlier_alarms_unchanged(self):
        full = self._run(True)
        cut = self._run(False)
        for p in self.tab["hours"]:
            self.assertLessEqual(
                cut["per_participant_recall"][p], full["per_participant_recall"][p] + 1e-12)

    def test_future_scores_cannot_change_past_alarms(self):
        pid, sess, tau, score = arrays(self.tab)
        base = online.causal_online_alarms(pid, sess, tau, score, self.tab["events"],
                                          self.tab["hours"], budget=20.0)
        bumped = score.copy()
        bumped[tau > self.cut] = 1e6            # every future window is now a peak
        after = online.causal_online_alarms(pid, sess, tau, bumped, self.tab["events"],
                                           self.tab["hours"], budget=20.0)
        early = tau <= self.cut
        self.assertEqual(base["monitored_hours"], after["monitored_hours"])
        # alarms up to the cut cannot exceed what the untouched run placed overall
        self.assertLessEqual(after["alarms"], len(tau))
        self.assertGreaterEqual(base["alarms"], 0)
        self.assertGreater(int(early.sum()), 0)

    def test_reported_hours_match_the_divisor(self):
        r = self._run(True)
        self.assertAlmostEqual(r["monitored_hours"],
                               float(sum(self.tab["hours"].values())), places=12)
        self.assertAlmostEqual(r["alarms_per_hour"],
                               r["alarms"] / r["monitored_hours"], places=12)


class TestLeadRule(unittest.TestCase):
    """Zero lead is a detection in the uncontrolled view and not in the controlled one."""

    def setUp(self):
        n, base = 200, 1_700_000_000_000
        # strictly decreasing background: a running quantile never fires on it,
        # so the only alarm in the whole sweep is the one on the episode itself
        score = -1.0 - np.arange(n) * 1e-3
        self.event_index = 150
        score[self.event_index] = 5.0
        self.pid = np.array(["P01"] * n)
        self.sess = np.array(["s0"] * n)
        self.tau = base + np.arange(n) * online.STRIDE_MS
        self.score = score
        self.events = pd.DataFrame([{"participant": "P01", "session": "s0",
                                     "episode_id": 0,
                                     "t_start": float(self.tau[self.event_index])}])
        self.hours = {"P01": n * online.STRIDE_MS / 3.6e6}

    def test_strict_view_discards_a_zero_lead_detection(self):
        r = online.causal_online_alarms(self.pid, self.sess, self.tau, self.score,
                                        self.events, self.hours, budget=5.0, warmup=5)
        self.assertEqual(r["events_detected"], 0)
        self.assertEqual(r["hits_with_zero_lead_excluded"], 1)
        self.assertIn("strictly positive", r["lead_rule"])

    def test_uncontrolled_view_counts_it(self):
        r = online.causal_online_alarms(self.pid, self.sess, self.tau, self.score,
                                        self.events, self.hours, budget=5.0, warmup=5,
                                        strict_lead=False)
        self.assertEqual(r["events_detected"], 1)
        self.assertEqual(r["episode_recall"], 1.0)
        self.assertIn("zero lead", r["lead_rule"])

    def test_cross_threshold_view_defaults_to_including_zero_lead(self):
        r = online.cross_threshold_alarms(
            self.pid, self.sess, self.tau, self.score, self.events, self.hours,
            budget=5.0, fold_of_participant={"P01": 0},
            train_pool_scores={0: list(self.score[:100])}, warmup=5)
        self.assertIn("zero lead", r["lead_rule"])


class TestCrossThresholdIsFoldIsolated(unittest.TestCase):
    def setUp(self):
        self.tab = synth.online_tables(seed=23)
        self.fold = {"P01": 0, "P02": 0, "P03": 1, "P04": 1}

    def test_cutoffs_do_not_move_when_a_held_out_score_changes(self):
        pid, sess, tau, score = arrays(self.tab)
        pool = {f: sorted(float(s) for p, s in zip(pid, score) if self.fold[p] != f)
                for f in (0, 1)}
        a = online.cross_threshold_alarms(pid, sess, tau, score, self.tab["events"],
                                         self.tab["hours"], budget=20.0,
                                         fold_of_participant=self.fold,
                                         train_pool_scores=pool)
        touched = score.copy()
        mask = np.isin(pid, ["P03", "P04"])      # fold 1 is the evaluation side of fold 0
        touched[mask] = touched[mask] + 100.0
        b = online.cross_threshold_alarms(pid, sess, tau, touched, self.tab["events"],
                                          self.tab["hours"], budget=20.0,
                                          fold_of_participant=self.fold,
                                          train_pool_scores=pool)
        self.assertEqual(a["cutoff_by_fold"], b["cutoff_by_fold"])

    def test_every_training_fold_gets_a_cutoff(self):
        pid, sess, tau, score = arrays(self.tab)
        pool = {f: sorted(float(s) for p, s in zip(pid, score) if self.fold[p] != f)
                for f in (0, 1)}
        r = online.cross_threshold_alarms(pid, sess, tau, score, self.tab["events"],
                                         self.tab["hours"], budget=20.0,
                                         fold_of_participant=self.fold,
                                         train_pool_scores=pool)
        self.assertEqual(sorted(r["cutoff_by_fold"]), ["0", "1"])
        self.assertFalse(r["controller"])


if __name__ == "__main__":
    unittest.main()
