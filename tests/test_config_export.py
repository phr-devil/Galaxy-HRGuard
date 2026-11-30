"""The exported protocol must stay equal to the code that enforces it.

`configs/protocol.json` is generated, and a generated file that nobody checks
silently becomes a second source of truth.  This test rebuilds the export from the
modules and compares it to the committed file, so a constant changed in a module
without re-running `scripts/gen_configs.py` fails the suite.
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrguard import arms, figuredata, measure, online, stats


def load_generator():
    spec = importlib.util.spec_from_file_location("gen_configs",
                                                  ROOT / "scripts" / "gen_configs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestProtocolExport(unittest.TestCase):
    def test_committed_file_matches_the_generator(self):
        committed = json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(load_generator().build_config(), committed,
                         "configs/protocol.json is stale; run scripts/gen_configs.py")

    def test_every_section_is_present(self):
        committed = json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))
        for key in ("split", "windowing", "clock_rule", "statistics", "prediction",
                    "online_alerting", "statistics_detail", "figure_data"):
            self.assertIn(key, committed)

    def test_five_arm_section_lists_every_arm(self):
        cfg = json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["prediction"]["arms"], list(arms.ARMS))
        self.assertEqual(cfg["prediction"]["hyperparameter_search"], "none; the learner is fixed")
        self.assertEqual(cfg["prediction"]["learner"], arms.LEARNER)

    def test_online_section_states_each_lead_rule(self):
        cfg = json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))
        views = cfg["online_alerting"]["views"]
        self.assertIn("strictly positive", views["controlled"]["lead_rule"])
        self.assertIn("zero lead", views["uncontrolled"]["lead_rule"])
        self.assertIn("zero lead", views["crossthreshold"]["lead_rule"])
        self.assertTrue(all(v["interchangeable_with_causal"] is False for v in views.values()))


class TestConstantsAgreeAcrossModules(unittest.TestCase):
    def test_window_and_stride_are_shared(self):
        self.assertEqual(arms.WINDOW_MS, online.WINDOW_MS)
        self.assertEqual(arms.WINDOW_MS, figuredata.WINDOW_MS)
        self.assertEqual(arms.WINDOW_MS, measure.WINDOW_MS)
        self.assertEqual(arms.STRIDE_MS, online.STRIDE_MS)
        self.assertEqual(arms.STRIDE_MS, figuredata.STRIDE_MS)
        self.assertEqual(arms.STRIDE_MS, measure.STRIDE_MS)
        self.assertEqual(arms.LEAD_MS, online.LEAD_MS)

    def test_budgets_are_the_published_grid(self):
        self.assertEqual(arms.BUDGETS_PER_HOUR, (5.0, 10.0, 20.0, 40.0))

    def test_exported_seeds_match_the_procedures_they_describe(self):
        cfg = json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))
        detail = cfg["statistics_detail"]
        self.assertEqual(detail["paired_bootstrap_reps"], stats.DEFAULT_BOOT)
        self.assertEqual(detail["auroc_bootstrap_reps"], stats.AUROC_BOOT_REPS)
        self.assertEqual(detail["auroc_bootstrap_seed"], stats.AUROC_BOOT_SEED)
        self.assertEqual(cfg["statistics"]["default_n_boot"], measure.E1_BOOT_REPS)
        self.assertEqual(cfg["statistics"]["seed"], measure.E1_BOOT_SEED)
        self.assertNotEqual(stats.DEFAULT_SEED, stats.AUROC_BOOT_SEED)

    def test_online_series_excludes_the_constant_arm(self):
        self.assertEqual(set(figuredata.ONLINE_MODELS),
                         set(arms.ARMS) - {"B0_persistence"})


if __name__ == "__main__":
    unittest.main()
