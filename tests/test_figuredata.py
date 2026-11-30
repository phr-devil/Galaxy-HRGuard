"""Tests for the figure-data layer.

The rules that matter here are representational, not aesthetic: an episode is one
event and not five overlapping windows, a missing value stays missing instead of
becoming zero, and a figure example is chosen by a rule that a reader could apply
again rather than by hand.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hrguard import figuredata as fd
from tests import synth


def grid(pid, sess, flags, errs, base=1_700_000_000_000, stride=fd.STRIDE_MS):
    rows = []
    for k, (f, e) in enumerate(zip(flags, errs)):
        rows.append({"participant": pid, "session": sess,
                     "start_ms": base + k * stride, "y_unreliable": int(f != 0),
                     "y_error": int(f == 1), "y_missing": int(f == 2),
                     "watch_missing": int(f == 2), "bad10": int(f == 1),
                     "error_bpm": e})
    return pd.DataFrame(rows)


class TestEpisodes(unittest.TestCase):
    def test_overlapping_windows_become_one_episode(self):
        flags = [0, 1, 1, 1, 1, 0]
        errs = [np.nan, 12.0, 14.0, 16.0, 18.0, np.nan]
        u = grid("P01", "s0", flags, errs)
        eps = fd.failure_episodes(u, "y_unreliable")
        self.assertEqual(len(eps), 1)
        r = eps.iloc[0]
        self.assertEqual(r.n_windows, 4)
        self.assertAlmostEqual(r.duration_s, 14.0)   # 3 strides + one 8 s window

    def test_gap_above_the_threshold_splits_the_episode(self):
        flags = [1, 1, 0, 1, 1]
        u = grid("P01", "s0", flags, [12.0, 12.0, np.nan, 12.0, 12.0])
        self.assertEqual(len(fd.failure_episodes(u, "y_unreliable")), 2)

    def test_mean_error_is_the_episode_mean_not_its_first_window(self):
        flags = [1, 1, 1]
        errs = [30.0, 10.0, 20.0]
        u = grid("P01", "s0", flags, errs)
        r = fd.failure_episodes(u, "y_unreliable").iloc[0]
        self.assertAlmostEqual(r.mean_error_bpm, 20.0)
        self.assertNotAlmostEqual(r.mean_error_bpm, 30.0)

    def test_episodes_never_span_a_session(self):
        a = grid("P01", "s0", [1, 1], [12.0, 12.0])
        b = grid("P01", "s1", [1, 1], [12.0, 12.0],
                 base=1_700_000_100_000)
        eps = fd.failure_episodes(pd.concat([a, b], ignore_index=True), "y_unreliable")
        self.assertEqual(len(eps), 2)
        self.assertEqual(sorted(eps.session), ["s0", "s1"])


class TestCcdf(unittest.TestCase):
    def test_step_curve_is_monotone_and_uses_observed_durations_only(self):
        u = pd.concat([
            grid("P01", "s0", [1, 1, 1, 0, 2, 2], [12.0] * 3 + [np.nan] * 3),
            grid("P02", "s0", [1, 1, 0, 2], [14.0, 14.0, np.nan, np.nan]),
        ], ignore_index=True)
        c = fd.ccdf(u)
        for cls, g in c.groupby("event_class"):
            g = g.sort_values("duration_s")
            self.assertTrue((np.diff(g.survival_probability) <= 1e-12).all(), cls)
            self.assertEqual(int(g.n_events_total.iloc[0]), len(
                fd.failure_episodes(u, "y_missing" if cls == "insufficient" else "y_error")))
        self.assertFalse(c.survival_probability.isna().any())
        self.assertTrue((c.survival_probability > 0).all())


class TestPickEpisode(unittest.TestCase):
    def test_picks_the_episode_nearest_the_cohort_median(self):
        eps, sess = synth.episode_frame()
        pid, _, _, _, _ = fd.pick_episode(eps, sess, 16.0, cohort_median_error=21.0)
        self.assertEqual(pid, "P02")

    def test_without_a_reference_error_it_takes_the_earliest(self):
        eps, sess = synth.episode_frame()
        pid, *_ = fd.pick_episode(eps, sess, 16.0, None)
        self.assertEqual(pid, "P01")

    def test_missing_context_is_relaxed_only_as_a_last_resort(self):
        eps, sess = synth.episode_frame()
        sess["P01"] = [("s0", 0, 20_000)]      # P01 sits at the very start of a session
        pid, *_ = fd.pick_episode(eps, sess, 16.0, cohort_median_error=10.0)
        self.assertEqual(pid, "P02")

    def test_is_deterministic(self):
        eps, sess = synth.episode_frame()
        first = fd.pick_episode(eps, sess, 16.0, 20.0)
        for _ in range(3):
            self.assertEqual(fd.pick_episode(eps, sess, 16.0, 20.0), first)

    def test_unknown_duration_raises(self):
        eps, sess = synth.episode_frame()
        with self.assertRaises(RuntimeError):
            fd.pick_episode(eps, sess, 999.0)


class TestSessions(unittest.TestCase):
    def test_enter_exit_pairs_in_arrival_order(self):
        ev = pd.DataFrame([
            {"session": "s0", "status": "ENTER", "timestamp": 1000},
            {"session": "s0", "status": "EXIT", "timestamp": 20000},
            {"session": "s0", "status": "ENTER", "timestamp": 30000},
            {"session": "s0", "status": "EXIT", "timestamp": 40000},
        ])
        out = fd.sessions_from_events(ev)
        self.assertEqual(out, [("s0", 1000, 20000), ("s0", 30000, 40000)])

    def test_a_slice_shorter_than_a_window_is_dropped(self):
        ev = pd.DataFrame([{"session": "s0", "status": "ENTER", "timestamp": 0},
                           {"session": "s0", "status": "EXIT", "timestamp": 1000}])
        self.assertEqual(fd.sessions_from_events(ev), [])

    def test_unpaired_exit_is_ignored(self):
        ev = pd.DataFrame([{"session": "s0", "status": "EXIT", "timestamp": 5000},
                           {"session": "s0", "status": "ENTER", "timestamp": 9000},
                           {"session": "s0", "status": "EXIT", "timestamp": 9000 + fd.WINDOW_MS}])
        self.assertEqual(fd.sessions_from_events(ev), [("s0", 9000, 9000 + fd.WINDOW_MS)])


class TestConfidencePanels(unittest.TestCase):
    def test_share_and_pct_are_the_same_number_on_two_scales(self):
        u, _f = synth.window_grid()
        for name, (share, pct) in {
            "population": ("share_of_reference_valid", "pct_of_reference_valid"),
        }.items():
            tab = fd.population(u, {"primary_estimand_E1": {
                "n_wrong": 147, "n_refused": 1066, "denominator": 1213,
                "windows_total": 1213,
                "point_estimate": 147 / 1213,
                "ci95_participant_cluster_bootstrap": [0.05, 0.21]},
                "cohort": {"n_evaluable": 5}})
            self.assertTrue(np.allclose(tab[pct], 100.0 * tab[share]))

    def test_conditional_accuracy_conditions_on_reported_windows(self):
        u, _f = synth.window_grid()
        a = fd.availability(u)
        for r in a.itertuples():
            self.assertAlmostEqual(r.availability, r.n_reported_windows / r.n_reference_valid_windows)
            if r.n_reported_windows:
                self.assertAlmostEqual(r.conditional_accuracy,
                                       r.n_correct_windows / r.n_reported_windows)

    def test_coverage_gap_is_the_flattery_of_conditioning_on_delivery(self):
        u, _f = synth.window_grid()
        g = fd.coverage_gap(u)
        for r in g.itertuples():
            self.assertAlmostEqual(r.gap_pp,
                                   100.0 * (r.conditional_accuracy - r.full_correct_coverage))
            self.assertGreaterEqual(r.gap_pp, -1e-9)


class TestWorkbookWriting(unittest.TestCase):
    def test_index_reports_real_rows_and_provenance(self):
        status = {"05_Fig3a": "PASS", "01_Fig1": "NOT_APPLICABLE"}
        sheets = {"05_Fig3a": pd.DataFrame({"cohort": ["DEV"], "source_file": ["x.csv"]})}
        idx = fd.index_table(status, sheets)
        self.assertEqual(len(idx), len(fd.FIGURE_PLAN))
        row = idx[idx.sheet_name == "05_Fig3a"].iloc[0]
        self.assertEqual(int(row.n_data_rows), 1)
        self.assertEqual(row.source_file, "x.csv")
        self.assertEqual(row.verification_status, "PASS")
        self.assertEqual(idx[idx.sheet_name == "01_Fig1"].iloc[0].verification_status,
                         "NOT_APPLICABLE")

    def test_sheet_names_follow_the_published_figures(self):
        panels = [row[1] for row in fd.FIGURE_PLAN]
        names = [row[0] for row in fd.FIGURE_PLAN]
        self.assertEqual(panels[0], "Fig.1")
        self.assertEqual(panels[-1], "Fig.S2c")
        self.assertEqual(len(set(names)), 18)
        self.assertEqual(len(set(fd.LEGACY_FIGURE_SHEETS.values())), 18)
        for name in names:
            self.assertIn(name, fd.LEGACY_FIGURE_SHEETS)

    def test_missing_values_are_written_blank_not_zero(self):
        import openpyxl
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "wb.xlsx"
            sheets = {"_status": {"05_Fig3a": "PASS"},
                      "05_Fig3a": pd.DataFrame({"cohort": ["DEV", "Confirm"],
                                                "value": [0.5, np.nan]})}
            fd.write_workbook(path, sheets)
            wb = openpyxl.load_workbook(path, data_only=True)
            self.assertEqual(wb.sheetnames, ["00_INDEX", "05_Fig3a"])
            ws = wb["05_Fig3a"]
            self.assertEqual(ws.cell(row=2, column=2).value, 0.5)
            self.assertIsNone(ws.cell(row=3, column=2).value)


if __name__ == "__main__":
    unittest.main()
