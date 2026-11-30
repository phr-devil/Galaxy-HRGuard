#!/usr/bin/env python
"""One entry point for every supported reproduction path.

The stages themselves live in the numbered scripts.  This file only chooses
paths and calls them; it contains no scientific logic and no second copy of
any protocol constant.  Run ``python scripts/reproduce.py --help`` for the list
of views.  ``check`` and ``demo`` need no licensed data; ``dev`` and everything
after it do.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DEFAULT_OUT = ROOT / "outputs"
SEALED = ROOT / "evidence" / "V1_7_CONFIRMATION_RESULT.json"
MODULES = ("hrguard", "hrguard.raw", "hrguard.windows", "hrguard.signals",
           "hrguard.endpoint", "hrguard.features", "hrguard.measure",
           "hrguard.arms", "hrguard.stats", "hrguard.online",
           "hrguard.figuredata", "hrguard.composition", "hrguard.blocks",
           "hrguard.within", "hrguard.outage", "hrguard.prepare",
           "hrguard.preflight", "hrguard.alignment", "hrguard.macro_verify")


def stage(name: str, args: list[str], py: Path, dry: bool, out: Path | None = None) -> None:
    cmd = [str(py), str(SCRIPTS / name), *map(str, args)]
    print("+", " ".join(cmd), flush=True)
    if not dry:
        env = os.environ.copy()
        if out is not None:
            # Stages that write through hrguard.paths.output_dir take this
            # variable rather than --out; keeping them inside --out prevents a
            # second, silently diverging copy of the outputs.
            env["HRGUARD_OUTPUT"] = str(out)
        subprocess.run(cmd, cwd=ROOT, check=True, env=env)


def paths(args) -> tuple[Path, Path]:
    out = Path(args.out).resolve()
    data_arg = getattr(args, "data", None)
    raw = Path(data_arg or os.environ.get("HRGUARD_DATA") or (ROOT / "data" / "raw")).resolve()
    return out, raw


def evidence_paths(out: Path) -> dict[str, Path]:
    ev = out / "evidence"
    return {
        "audit": ev / "raw_audit_dev.json",
        "probe": ev / "window_probe_dev.json",
        "signals": ev / "dev_features.csv",
        "universe": ev / "pivot" / "endpoint_audit_windows.csv",
        "features": ev / "pivot" / "pivot_features.csv",
        "receipt": ev / "feature_receipt.json",
        "crossfit": ev / "pivot" / "crossfit.json",
        "oof": ev / "pivot" / "crossfit_oof.csv",
        "online": ev / "pivot" / "online.json",
        "plot": out / "figures" / "plot_data.xlsx",
    }


def require_data(raw: Path, dry: bool = False) -> None:
    if dry or raw.is_dir():
        return
    if not raw.is_dir():
        raise SystemExit(
            f"raw data root not found: {raw}\n"
            "Set HRGUARD_DATA or pass --data. See data/README.md for the dataset.")


def do_check(py: Path, dry: bool) -> None:
    if dry:
        print(f"+ {py} -m pytest -q")
        print(f"+ {py} {SCRIPTS / '11_build_result.py'}")
        return
    sys.path.insert(0, str(ROOT / "src"))
    for name in MODULES:
        importlib.import_module(name)
    print(f"imported {len(MODULES)} modules")
    subprocess.run([str(py), "-m", "pytest", "-q"], cwd=ROOT, check=True)
    subprocess.run([str(py), str(SCRIPTS / "11_build_result.py")], cwd=ROOT, check=True)

    def strip(d):
        if isinstance(d, dict):
            return {k: strip(v) for k, v in d.items()
                    if k not in {"generated_at", "output_path"}}
        if isinstance(d, list):
            return [strip(v) for v in d]
        return d

    built = json.loads((ROOT / "outputs" / "V1_7_CONFIRMATION_RESULT.json").read_text())
    committed = json.loads(SEALED.read_text())
    if strip(built) != strip(committed):
        raise SystemExit("assembled headline record differs from evidence/V1_7_CONFIRMATION_RESULT.json")
    print("check OK: imports, unit tests and headline reassembly")


def do_demo(py: Path, dry: bool) -> None:
    if dry:
        print(f"+ {py} scripts/reproduce.py demo")
        return
    sys.path.insert(0, str(ROOT / "src"))
    from hrguard import measure, stats

    # A five-window toy cohort: three correct, one wrong, one with no output.
    errors = [4.0, -6.0, 9.0, 18.0, None]
    reliable = [e is not None for e in errors]
    wrong = [i for i, e in enumerate(errors)
             if e is not None and abs(e) > measure.ERROR_THRESHOLD_BPM]
    missing = [i for i, ok in enumerate(reliable) if not ok]
    e1 = len(wrong) / (len(wrong) + len(missing))
    score = [0.1, 0.3, 0.2, 0.9, 0.8]
    truth = [0, 0, 0, 1, 1]
    print(f"window threshold: |watch - reference| > {measure.ERROR_THRESHOLD_BPM:g} bpm")
    print(f"reference-valid windows: {sum(reliable)}/5; wrong: {len(wrong)}; "
          f"no output: {len(missing)}")
    print(f"E1 = {len(wrong)} / ({len(wrong)} + {len(missing)}) = {e1:.4f}")
    print(f"toy AUROC: {stats.auroc(truth, score):.4f}")
    print("demo OK: no licensed data, no file writes")


def do_dev(args, py: Path, dry: bool) -> None:
    out, raw = paths(args)
    require_data(raw, dry)
    p = evidence_paths(out)
    for f in p.values():
        f.parent.mkdir(parents=True, exist_ok=True)
    stage("01_audit_raw.py", ["--raw", raw, "--out", p["audit"]], py, dry, out=out)
    stage("02_probe_windows.py", ["--raw", raw, "--audit", p["audit"],
                                  "--out", p["probe"]], py, dry, out=out)
    stage("03_extract_signals.py", ["--raw", raw, "--audit", p["audit"],
                                    "--probe", p["probe"], "--out", p["signals"]], py, dry, out=out)
    stage("04_build_universe.py", ["--raw", raw, "--audit", p["audit"],
                                   "--out", p["universe"].with_name("endpoint_audit.json")], py, dry, out=out)
    stage("05_extract_features.py", ["--raw", raw, "--audit", p["audit"],
                                     "--universe", p["universe"],
                                     "--old-features", p["signals"],
                                     "--out", p["features"], "--receipt", p["receipt"]], py, dry, out=out)
    stage("06_dev_verify.py", ["--stage", "dev-verify", "--raw", raw], py, dry, out=out)
    stage("11_build_result.py", [], py, dry, out=out)


def do_predict(args, py: Path, dry: bool) -> None:
    out, _ = paths(args)
    p = evidence_paths(out)
    for f in (p["features"], p["universe"]):
        if not dry and not f.exists():
            raise SystemExit(f"missing {f}; run `reproduce.py dev` first")
    stage("13_cross_fit.py", ["--features", p["features"], "--universe", p["universe"],
                              "--out", p["crossfit"]], py, dry, out=out)


def do_online(args, py: Path, dry: bool) -> None:
    out, _ = paths(args)
    p = evidence_paths(out)
    for f in (p["oof"], p["universe"]):
        if not dry and not f.exists():
            raise SystemExit(f"missing {f}; run `reproduce.py predict` first")
    stage("14_online_audit.py", ["--oof", p["oof"], "--universe", p["universe"],
                                 "--out", p["online"], "--policy", "all"], py, dry, out=out)


def do_figures(args, py: Path, dry: bool) -> None:
    out, raw = paths(args)
    p = evidence_paths(out)
    cmd = ["--universe", p["universe"], "--sealed", SEALED,
           "--crossfit", p["crossfit"], "--online", p["online"], "--out", p["plot"]]
    if args.with_traces:
        require_data(raw, dry)
        cmd += ["--raw", raw, "--audit", p["audit"]]
    for f in (p["universe"], p["crossfit"], p["online"]):
        if not dry and not f.exists():
            raise SystemExit(f"missing {f}; run `reproduce.py dev predict online` first")
    p["plot"].parent.mkdir(parents=True, exist_ok=True)
    stage("15_build_figure_data.py", cmd, py, dry, out=out)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print commands only")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="no data: imports, tests, headline reassembly")
    sub.add_parser("demo", help="no data: a five-window synthetic example")
    for name, help_text in (
        ("dev", "measurement stages 01-06 on the development cohort (needs data)"),
        ("predict", "five-arm cross-fitting and out-of-fold scores"),
        ("online", "all three deployment views at all four budgets"),
        ("figures", "18-panel plot-data workbook in manuscript order"),
        ("all", "check, dev, predict, online and figures"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--data", default=None,
                       help="raw data root (default: $HRGUARD_DATA or data/raw)")
        p.add_argument("--out", default=str(DEFAULT_OUT), help="output root")
        if name in ("figures", "all"):
            p.add_argument("--with-traces", action="store_true",
                           help="include Fig.2a/2b raw traces (needs data)")
    args = ap.parse_args()
    py = Path(sys.executable)
    dry = args.dry_run

    if args.command == "check":
        do_check(py, dry)
    elif args.command == "demo":
        do_demo(py, dry)
    elif args.command == "dev":
        do_dev(args, py, dry)
    elif args.command == "predict":
        do_predict(args, py, dry)
    elif args.command == "online":
        do_online(args, py, dry)
    elif args.command == "figures":
        do_figures(args, py, dry)
    elif args.command == "all":
        do_check(py, dry)
        do_dev(args, py, dry)
        do_predict(args, py, dry)
        do_online(args, py, dry)
        do_figures(args, py, dry)
    if not dry:
        print(f"reproduce {args.command} OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
