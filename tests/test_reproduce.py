"""The public entry point must be usable without licensed data."""
import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("reproduce", ROOT / "scripts" / "reproduce.py")
reproduce = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reproduce)


class TestReproduceEntry(unittest.TestCase):
    def test_help_lists_every_view(self):
        out = subprocess.run([sys.executable, str(ROOT / "scripts" / "reproduce.py"), "--help"],
                             capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(out.returncode, 0, out.stderr)
        for view in ("check", "demo", "dev", "predict", "online", "figures", "all"):
            self.assertIn(view, out.stdout)

    def test_dry_run_all_needs_no_data_and_uses_the_right_universe(self):
        out = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "reproduce.py"),
             "--dry-run", "all", "--out", str(ROOT / "outputs" / "drytest")],
            capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("endpoint_audit.json", out.stdout)
        self.assertIn("endpoint_audit_windows.csv", out.stdout)
        self.assertIn("--policy all", out.stdout)
        self.assertEqual(out.stdout.count("+ "), 12)

    def test_evidence_paths_are_inside_the_output_root(self):
        p = reproduce.evidence_paths(ROOT / "outputs")
        self.assertTrue(all(path.is_absolute() for path in p.values()))
        self.assertEqual(p["oof"].name, "crossfit_oof.csv")
        self.assertEqual(p["plot"].parts[-2:], ("figures", "plot_data.xlsx"))


if __name__ == "__main__":
    unittest.main()
