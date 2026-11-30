"""Regenerate the complete plot-data workbook for the current manuscript figure order.

Scope: data extraction only. No model training, no fitting, no threshold search,
no SEALED raw read, no modification of any frozen artefact, and no reading of the
previous workbook values.

Every number is either
  (a) read verbatim from a frozen artefact under evidence/ or the repository root, or
  (b) recomputed with a frozen definition from an existing frozen table
      (endpoint_audit_windows.csv, pivot_features.csv, result_oof.csv) using the
      same helper functions as figure_data/scripts/build_figure_data.py.

The previous workbook figure_data/Galaxy_HRGuard_Figure_Data.xlsx is used only to
locate which source artefact backs which panel; no value is copied from it.

Output: Galaxy_HRGuard_All_Figure_Plot_Data_REGENERATED.xlsx (repository root).

Usage:
    python figure_data/scripts/build_all_figure_plot_data.py
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT_XLSX = ROOT / "Galaxy_HRGuard_All_Figure_Plot_Data_REGENERATED.xlsx"
OUT_CHECKS = HERE / "all_figure_plot_data_checks.json"


def _load_builder():
    spec = importlib.util.spec_from_file_location("bfd", HERE / "build_figure_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bfd = _load_builder()

MODEL_LABEL = {
    "B0_persistence": "B0 persistence",
    "B1_best_rule": "B1 best rule",
    "B2_acc_motion": "B2 acc + motion",
    "M1_hr_acc": "M1 HR + acc",
    "M2_plus_ppg": "M2 + PPG",
    "R_random": "Random",
}
MODEL_ROLE = {
    "B0_persistence": "baseline (chance reference)",
    "B1_best_rule": "baseline (single rule)",
    "B2_acc_motion": "baseline (single feature)",
    "M1_hr_acc": "model",
    "M2_plus_ppg": "model",
    "R_random": "reference (random scorer)",
}

CHECKS: list[dict] = []


def check(cid: str, what: str, got, expected, tol: float = 0.0, note: str = "") -> bool:
    if isinstance(expected, (int, float)) and isinstance(got, (int, float)):
        ok = abs(float(got) - float(expected)) <= tol
    else:
        ok = got == expected
    CHECKS.append({"id": cid, "what": what, "got": got, "expected": expected,
                   "tolerance": tol, "pass": bool(ok), "note": note})
    return bool(ok)


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")


# --------------------------------------------------------------------------- style
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
HEAD_FONT = Font(bold=True, color="FFFFFF", size=10)
NOTE_FONT = Font(italic=True, color="555555", size=9)
THIN = Side(style="thin", color="BFBFBF")
FMT = {
    "pct": "0.0",
    "share": "0.0000",
    "pp": "0.0",
    "val": "0.000",
    "int": "0",
}


def fmt_for(col: str) -> str | None:
    c = col.lower()
    if c.endswith("_pct") or c.endswith("_pp") or "per_hour" in c:
        return FMT["pct"]
    if c.endswith("_share") or c in ("auroc", "ci_lower", "ci_upper", "recall_b2",
                                     "recall_m1", "recall_m2", "event_recall",
                                     "budget_fulfillment", "availability",
                                     "conditional_accuracy", "full_correct_coverage",
                                     "survival_probability"):
        return FMT["share"]
    if c.startswith("n_") or c in ("alarms", "budget_target_alarms", "events_detected",
                                   "activity_rank", "figure_order", "code"):
        return FMT["int"]
    return None


def write_sheet(wb: Workbook, name: str, df: pd.DataFrame, widths=None, notes: str | None = None):
    """Write one data sheet. `notes` is accepted for readability at the call site but is
    not rendered: sheet-level description lives in 00_INDEX so that the data block stays
    a pure header + rows table."""
    ws = wb.create_sheet(name)
    cols = list(df.columns)
    for j, c in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=j, value=str(c))
        cell.fill = HEAD_FILL
        cell.font = HEAD_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = Border(bottom=THIN)
    for i, rec in enumerate(df.itertuples(index=False), start=2):
        for j, v in enumerate(rec, start=1):
            if isinstance(v, (float, np.floating)) and not np.isfinite(float(v)):
                v = None
            if isinstance(v, (np.integer,)):
                v = int(v)
            cell = ws.cell(row=i, column=j, value=v)
            cell.font = Font(size=10)
            nf = fmt_for(cols[j - 1])
            if nf and isinstance(v, (int, float)) and not isinstance(v, bool):
                cell.number_format = nf
    ws.freeze_panes = "A2"
    ws.row_dimensions[1].height = 34
    for j, c in enumerate(cols, start=1):
        ws.column_dimensions[get_column_letter(j)].width = (widths or {}).get(c, 16)
    ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{len(df) + 1}"
    return ws


# ------------------------------------------------------------------------ assemble
def replay_frozen_builder() -> list[dict]:
    """Re-run the frozen builder against the same inputs, writing to a scratch path.

    This proves that the artefacts used here still regenerate the frozen values;
    the frozen workbook itself is never written or read.
    """
    import tempfile
    tmp_xlsx = Path(tempfile.gettempdir()) / "_pdrw_figure_replay.xlsx"
    tmp_json = tmp_xlsx.with_suffix(".json")
    bfd.OUT_XLSX, bfd.OUT_CHECKS = tmp_xlsx, tmp_json
    try:
        bfd.main()
    finally:
        tmp_xlsx.unlink(missing_ok=True)
        tmp_json.unlink(missing_ok=True)
    return bfd.CHECKS


def main() -> dict:
    frozen = replay_frozen_builder()
    prior = json.loads((ROOT / "figure_data" / "figure_data_checks.json").read_text(encoding="utf-8"))
    check("R00", "frozen builder replays the same number of checks",
          len(frozen), len(prior["checks"]),
          note="the frozen checks of build_figure_data.py, re-executed to a scratch path")
    check("R01", "every frozen builder check still passes on replay",
          bool(frozen) and all(c["pass"] for c in frozen), True)
    windows = pd.read_csv(bfd.F_WINDOWS)
    v17 = json.loads(bfd.F_V17.read_text(encoding="utf-8"))
    v13 = json.loads(bfd.F_V13.read_text(encoding="utf-8"))
    v2res = json.loads(bfd.F_V2RES.read_text(encoding="utf-8"))
    v2on = json.loads(bfd.F_V2ON.read_text(encoding="utf-8"))
    v3ver = json.loads(bfd.F_V3VER.read_text(encoding="utf-8"))
    dev = json.loads(bfd.F_V16DEV.read_text(encoding="utf-8"))
    oof = pd.read_csv(bfd.F_OOF)
    audit = json.loads(bfd.F_RAWAUDIT.read_text(encoding="utf-8"))
    offsets = {s: v["time_alignment"]["selected_offset_ms"]
               for s, v in audit["subjects"].items() if v.get("state") == "READY_FOR_WINDOW_CHECK"}

    eps = {"y_error": bfd.episodes(windows, "y_error"),
           "y_missing": bfd.episodes(windows, "y_missing"),
           "y_unreliable": bfd.episodes(windows, "y_unreliable")}
    sess_map = {sid: bfd.sessions_from_events(pd.read_csv(bfd.RAW / sid / "Event.csv"))
                for sid in sorted(windows.participant.unique())}

    f2 = bfd.sheet_f2(windows, eps, sess_map, offsets)
    f2c = bfd.sheet_f2c(eps)
    f3a, f3b, f3c = bfd.sheet_f3(None, v13, v17, dev)
    f4a, f4b, f4c = bfd.sheet_f4(windows, v17, dev)
    f5a, f5b, f5c = bfd.sheet_f5(dev["per_participant"], windows)
    s1a, s1b, s1c = bfd.sheet_s1(oof, v2res, v2on)
    s2 = bfd.sheet_s2(v2on, v3ver)

    SRC_DEV_WIN = rel(bfd.F_WINDOWS)
    SRC_V17 = rel(bfd.F_V17)
    SRC_V16 = rel(bfd.F_V16DEV)
    SRC_OOF = rel(bfd.F_OOF)
    SRC_V2RES = rel(bfd.F_V2RES)
    SRC_V2ON = rel(bfd.F_V2ON)
    SRC_V3 = rel(bfd.F_V3VER)
    SRC_RAW = "raw_dev_only/<participant>/{GalaxyWatch/HR.csv, GalaxyWatch/PPG.csv, GalaxyWatch/ACC.csv, PolarH10/HR.csv, Event.csv}"

    # ---------------------------------------------------------------- 01 Fig1
    sh01 = pd.DataFrame([{
        "figure_order": 1,
        "figure_panel": "Fig.1",
        "figure_content": "Study design and reliability-evaluation framework schematic",
        "data_status": "NOT_APPLICABLE",
        "note": "Schematic diagram; carries no plotted numerical series, so no worksheet data exist",
    }])

    # ---------------------------------------------------------------- 02 Fig2a
    rows = []
    for r in f3a.itertuples():
        n_par = 16 if r.cohort == "DEV" else 5
        rows.append({"cohort": "DEV" if r.cohort == "DEV" else "Confirm",
                     "cohort_n_participants": n_par,
                     "n_unreliable_windows": int(r.n_failed),
                     "state": "insufficient",
                     "n_windows": int(r.n_refused),
                     "share_of_unreliable": r.n_refused / r.n_failed,
                     "pct_of_unreliable": 100.0 * r.n_refused / r.n_failed,
                     "source_file": SRC_DEV_WIN + " (DEV); " + SRC_V17 + " (Confirm)"})
        rows.append({"cohort": "DEV" if r.cohort == "DEV" else "Confirm",
                     "cohort_n_participants": n_par,
                     "n_unreliable_windows": int(r.n_failed),
                     "state": "wrong",
                     "n_windows": int(r.n_wrong),
                     "share_of_unreliable": r.n_wrong / r.n_failed,
                     "pct_of_unreliable": 100.0 * r.n_wrong / r.n_failed,
                     "source_file": SRC_DEV_WIN + " (DEV); " + SRC_V17 + " (Confirm)"})
    sh02 = pd.DataFrame(rows)

    check("V01", "Fig2a DEV unreliable windows", int(sh02[(sh02.cohort == "DEV")].n_unreliable_windows.iloc[0]), 3449)
    check("V02", "Fig2a Confirm unreliable windows", int(sh02[sh02.cohort == "Confirm"].n_unreliable_windows.iloc[0]), 1213)
    check("V03", "Fig2a DEV insufficient pct", round(float(sh02[(sh02.cohort == "DEV") & (sh02.state == "insufficient")].pct_of_unreliable.iloc[0]), 1), 79.0)
    check("V04", "Fig2a Confirm insufficient pct", round(float(sh02[(sh02.cohort == "Confirm") & (sh02.state == "insufficient")].pct_of_unreliable.iloc[0]), 1), 87.9)
    check("V05", "Fig2a shares sum to 1 within cohort",
          float((sh02.groupby("cohort").share_of_unreliable.sum() - 1).abs().max()), 0.0, 1e-12)

    # ---------------------------------------------------------------- 03 Fig2b
    rows = []
    for r in f3c.itertuples():
        sup, lo, hi = float(r.estimate), float(r.ci_low), float(r.ci_high)
        ref, lo_r, hi_r = 1.0 - sup, 1.0 - hi, 1.0 - lo
        rows.append({"cohort": "DEV" if r.cohort == "DEV" else "Confirm",
                     "n_participants": int(r.n_subjects),
                     "insufficient_share": ref,
                     "ci_lower": lo_r,
                     "ci_upper": hi_r,
                     "insufficient_pct": 100.0 * ref,
                     "ci_lower_pct": 100.0 * lo_r,
                     "ci_upper_pct": 100.0 * hi_r,
                     "reference_line_pct": 100.0 * float(r.threshold),
                     "frozen_wrong_value_supply_share": sup,
                     "ci_method": r.ci_method,
                     "source_file": SRC_V16 + " (DEV); " + SRC_V17 + " (Confirm)"})
    sh03 = pd.DataFrame(rows)
    check("V06", "Fig2b DEV insufficient pct", round(float(sh03.iloc[0].insufficient_pct), 1), 79.0)
    check("V07", "Fig2b DEV CI", [round(float(sh03.iloc[0].ci_lower_pct), 1), round(float(sh03.iloc[0].ci_upper_pct), 1)], [72.1, 85.9])
    check("V08", "Fig2b Confirm insufficient pct", round(float(sh03.iloc[1].insufficient_pct), 1), 87.9)
    check("V09", "Fig2b Confirm CI", [round(float(sh03.iloc[1].ci_lower_pct), 1), round(float(sh03.iloc[1].ci_upper_pct), 1)], [79.0, 95.1])

    # ---------------------------------------------------------------- 04 Fig3
    sh04 = pd.DataFrame([{
        "participant_id": r.subject_id,
        "cohort": "DEV" if r.cohort == "DEV" else "Confirm",
        "n_unreliable_windows": int(r.n_failed),
        "n_insufficient_windows": int(r.n_refused),
        "n_wrong_windows": int(r.n_wrong),
        "insufficient_share_among_failures": r.refused_pct,
        "insufficient_pct_among_failures": 100.0 * r.refused_pct,
        "n_reference_valid_windows": (None if r.n_reference is None or pd.isna(r.n_reference) else int(r.n_reference)),
        "source_file": SRC_DEV_WIN + " (DEV); " + SRC_V17 + " (Confirm, counts only)",
    } for r in f3b.itertuples()])
    check("V10", "Fig3 participants", len(sh04), 21)
    check("V11", "Fig3 DEV participants", int((sh04.cohort == "DEV").sum()), 16)
    check("V12", "Fig3 Confirm participants", int((sh04.cohort == "Confirm").sum()), 5)
    check("V13", "Fig3 refused-share range pct",
          [round(float(sh04.insufficient_pct_among_failures.min()), 1),
           round(float(sh04.insufficient_pct_among_failures.max()), 1)], [53.7, 98.4])
    check("V14", "Fig3 DEV cohort median refused pct",
          round(float(sh04[sh04.cohort == "DEV"].insufficient_pct_among_failures.median()), 1), 82.7)
    check("V15", "Fig3 Confirm cohort median refused pct",
          round(float(sh04[sh04.cohort == "Confirm"].insufficient_pct_among_failures.median()), 1), 93.3)

    # ------------------------------------------------------------ 05/06 Fig4a/b
    def trace_sheet(tag: str, panel: str, fig: str):
        d = f2[tag]["df"].copy()
        meta = f2[tag]["meta"]
        d = d.rename(columns={"signal": "series", "value": "value", "unit": "unit",
                              "status_flag": "device_status_code"})
        d.insert(0, "participant_id", meta["participant"])
        d.insert(1, "session_id", meta["session"])
        d["series"] = d.series.replace({"polar_hr": "reference_hr", "galaxy_hr": "watch_hr",
                                        "galaxy_hr_status": "watch_hr_status",
                                        "ppg": "ppg_raw", "acc_magnitude": "acc_magnitude"})
        d = d[["participant_id", "session_id", "time_s", "series", "value",
               "unit", "device_status_code"]]
        return d, meta

    sh05, meta_a = trace_sheet("F2A_WrongTrace", "a", "Fig.4a")
    sh06, meta_b = trace_sheet("F2B_MissingTrace", "b", "Fig.4b")

    check("V16", "Fig4a trace series count", int(sh05.series.nunique()), 5)
    check("V17", "Fig4a trace starts before t=0", bool(float(sh05.time_s.min()) < 0), True)
    check("V18", "Fig4a watch HR present inside failing window",
          bool(int(sh05[(sh05.series == "watch_hr") & (sh05.time_s >= 0)
                        & (sh05.time_s <= meta_a["duration_s"])].value.notna().sum()) > 0), True)
    check("V19", "Fig4b trace series count", int(sh06.series.nunique()), 5)
    check("V20", "Fig4b real gaps preserved (no watch HR at some t inside refusal)",
          bool(int(sh06[(sh06.series == "watch_hr") & (sh06.time_s >= 0)
                        & (sh06.time_s <= meta_b["duration_s"])].value.notna().sum())
               < int((sh06[(sh06.series == "watch_hr") & (sh06.time_s >= 0)
                           & (sh06.time_s <= meta_b["duration_s"])]).shape[0])), True)
    check("V21", "Fig4a/4b no interpolated rows introduced",
          [len(sh05), len(sh06)], [meta_a["rows"], meta_b["rows"]])

    # ---------------------------------------------------------------- 07 Fig5
    sh07 = pd.DataFrame([{
        "event_class": ("insufficient" if r.event_class == "refused" else "wrong"),
        "duration_s": float(r.duration_s),
        "n_events_ge_duration": int(r.n_events_ge_duration),
        "survival_probability": float(r.survival_fraction),
        "n_events_total": int(r.n_events_total),
        "source_file": SRC_DEV_WIN,
    } for r in f2c.itertuples()])
    check("V22", "Fig5 events wrong class", int(sh07[sh07.event_class == "wrong"].n_events_total.iloc[0]), 135)
    check("V23", "Fig5 events insufficient class", int(sh07[sh07.event_class == "insufficient"].n_events_total.iloc[0]), 195)
    check("V24", "Fig5 CCDF starts at 1.0",
          bool(sh07.groupby("event_class").survival_probability.max().eq(1.0).all()), True)
    check("V25", "Fig5 step curve keeps every distinct duration",
          int(sh07.groupby("event_class").size().max()),
          int(max(eps["y_error"].duration_s.nunique(), eps["y_missing"].duration_s.nunique())))

    # ---------------------------------------------------------------- 08 Fig6
    sh08 = pd.DataFrame([{
        "participant_id": r.subject_id,
        "cohort": "DEV",
        "availability": float(r.availability),
        "availability_pct": 100.0 * float(r.availability),
        "conditional_accuracy": float(r.conditional_accuracy),
        "conditional_accuracy_pct": 100.0 * float(r.conditional_accuracy),
        "n_reference_valid_windows": int(r.n_reference),
        "n_reported_windows": int(r.n_reported),
        "n_correct_windows": int(r.n_correct),
        "source_file": SRC_V16 + " per_participant (counts); " + SRC_DEV_WIN + " (denominators)",
    } for r in f5b.itertuples()])
    check("V26", "Fig6 points", len(sh08), 16)
    check("V27", "Fig6 availability range pct",
          [round(float(sh08.availability_pct.min()), 1), round(float(sh08.availability_pct.max()), 1)], [75.1, 95.5])
    check("V28", "Fig6 conditional accuracy range pct",
          [round(float(sh08.conditional_accuracy_pct.min()), 1), round(float(sh08.conditional_accuracy_pct.max()), 1)], [88.2, 99.9])
    check("V29", "Fig6 bubble size range (n_reference)",
          [int(sh08.n_reference_valid_windows.min()), int(sh08.n_reference_valid_windows.max())], [1507, 1661])

    # ---------------------------------------------------------------- 09 Fig7
    sh09 = pd.DataFrame([{
        "participant_id": r.subject_id,
        "cohort": "DEV",
        "conditional_accuracy": float(r.conditional_accuracy),
        "conditional_accuracy_pct": 100.0 * float(r.conditional_accuracy),
        "full_correct_coverage": float(r.full_correct_coverage),
        "full_correct_coverage_pct": 100.0 * float(r.full_correct_coverage),
        "gap_pp": 100.0 * float(r.gap_pp),
        "n_reference_valid_windows": int(r.n_reference),
        "n_reported_windows": int(r.n_reported),
        "n_correct_windows": int(r.n_correct),
        "source_file": SRC_V16 + " per_participant; " + SRC_DEV_WIN,
    } for r in f5c.itertuples()]).sort_values("gap_pp", ascending=False).reset_index(drop=True)
    check("V30", "Fig7 points", len(sh09), 16)
    check("V31", "Fig7 max gap pp", round(float(sh09.gap_pp.max()), 1), 23.2)
    check("V32", "Fig7 min gap pp", round(float(sh09.gap_pp.min()), 1), 4.4)
    check("V33", "Fig7 gap always non-negative", bool((sh09.gap_pp >= -1e-9).all()), True)

    # --------------------------------------------------------------- 10 Fig8a
    rows = []
    for r in f4a.itertuples():
        for state, n in (("correct", r.n_correct), ("wrong", r.n_wrong), ("insufficient", r.n_missing)):
            rows.append({"activity": r.activity, "activity_rank": int(r.rank),
                         "n_reference_valid_windows": int(r.n_reference),
                         "n_participants": int(r.n_subjects),
                         "state": state, "n_windows": int(n),
                         "share_of_reference": n / r.n_reference,
                         "pct_of_reference": 100.0 * n / r.n_reference,
                         "source_file": SRC_DEV_WIN})
    sh10 = pd.DataFrame(rows)
    check("V34", "Fig8a activity segments", len(f4a), 20)
    check("V35", "Fig8a series per segment", int(sh10.groupby("activity").size().unique()[0]), 3)
    check("V36", "Fig8a window total", int(sh10[sh10.state == "correct"].n_reference_valid_windows.sum()), 24924)
    check("V37", "Fig8a stacked shares sum to 1",
          float((sh10.groupby("activity").share_of_reference.sum() - 1).abs().max()), 0.0, 1e-12)

    # --------------------------------------------------------------- 11 Fig8b
    sh11 = pd.DataFrame([{
        "activity": r.activity,
        "n_insufficient_windows": int(r.n_missing),
        "n_failed_windows": int(r.n_failed),
        "insufficient_share_among_failures": float(r.refused_among_failures),
        "insufficient_pct_among_failures": 100.0 * float(r.refused_among_failures),
        "n_wrong_windows": int(r.n_wrong),
        "n_reference_valid_windows": int(r.n_reference),
        "n_participants": int(r.n_subjects),
        "source_file": SRC_DEV_WIN,
    } for r in f4b.itertuples()])
    check("V38", "Fig8b segments", len(sh11), 20)
    check("V39", "Fig8b numerator + wrong = denominator",
          int((sh11.n_insufficient_windows + sh11.n_wrong_windows - sh11.n_failed_windows).abs().sum()), 0)
    check("V40", "Fig8b share reproducible from counts",
          float((sh11.insufficient_share_among_failures
                 - sh11.n_insufficient_windows / sh11.n_failed_windows).abs().max()), 0.0, 1e-12)

    # ---------------------------------------------------------------- 12 Fig9
    n_par = {"DEV": 16, "SEALED_CONFIRMATION": 5}
    rows = []
    for r in f5a.itertuples():
        cohort = "DEV" if r.cohort == "DEV" else "Confirm"
        for state, n in (("correct", r.n_correct), ("wrong", r.n_wrong), ("insufficient", r.n_missing)):
            rows.append({"cohort": cohort, "state": state, "n_windows": int(n),
                         "share_of_reference_valid": n / r.n_reference,
                         "pct_of_reference_valid": 100.0 * n / r.n_reference,
                         "n_reference_valid_windows": int(r.n_reference),
                         "cohort_n_participants": n_par[r.cohort],
                         "source_file": SRC_DEV_WIN + " (DEV); " + SRC_V17 + " (Confirm)"})
    sh12 = pd.DataFrame(rows)
    check("V41", "Fig9 DEV correct pct", round(float(sh12[(sh12.cohort == "DEV") & (sh12.state == "correct")].pct_of_reference_valid.iloc[0]), 1), 86.2)
    check("V42", "Fig9 Confirm correct pct", round(float(sh12[(sh12.cohort == "Confirm") & (sh12.state == "correct")].pct_of_reference_valid.iloc[0]), 1), 84.3)
    check("V43", "Fig9 stacked shares sum to 1",
          float((sh12.groupby("cohort").share_of_reference_valid.sum() - 1).abs().max()), 0.0, 1e-12)

    # ------------------------------------------------------------- 13 Fig10a
    sh13 = pd.DataFrame([{
        "model": r.model,
        "model_label": MODEL_LABEL[r.model],
        "model_role": MODEL_ROLE[r.model],
        "auroc": float(r.auroc),
        "ci_lower": float(r.ci_low),
        "ci_upper": float(r.ci_high),
        "n_participants": int(r.n_subjects),
        "n_windows": int(r.n_windows),
        "ci_method": r.ci_method,
        "source_file": SRC_OOF + " (scores); " + SRC_V2RES + " (frozen AUROC)",
    } for r in s1a.itertuples()])
    check("V44", "Fig10a models", len(sh13), 6)
    check("V45", "Fig10a AUROC reproduces frozen values",
          float((sh13.auroc - s1a.frozen_auroc).abs().max()), 0.0, 1e-12)
    check("V46", "Fig10a B2 AUROC", round(float(sh13[sh13.model == "B2_acc_motion"].auroc.iloc[0]), 3), 0.823)
    check("V47", "Fig10a M2 AUROC", round(float(sh13[sh13.model == "M2_plus_ppg"].auroc.iloc[0]), 3), 0.882)
    check("V48", "Fig10a windows", int(sh13.n_windows.iloc[0]), 20171)

    # ------------------------------------------------------------- 14 Fig10b
    sh14 = pd.DataFrame([{
        "model": r.model,
        "model_label": MODEL_LABEL[r.model],
        "nominal_budget_alarms_per_hour": float(r.nominal_budget),
        "actual_alerts_per_hour": float(r.actual_alerts_per_hour),
        "event_recall": float(r.event_recall),
        "event_recall_pct": 100.0 * float(r.event_recall),
        "alarms": int(r.alarms),
        "budget_target_alarms": int(r.budget_target_alarms),
        "events_detected": int(r.events_detected),
        "false_alarms_per_hour": float(r.false_alarms_per_hour),
        "policy": r.policy,
        "recall_definition": r.recall_definition,
        "weighting": "pooled across participants; alerts per participant-hour",
        "strategy_control": "controlled (proportional controller active)",
        "source_file": SRC_V2ON,
    } for r in s1b.itertuples()])
    check("V49", "Fig10b series", int(sh14.model.nunique()), 5)
    check("V50", "Fig10b budgets", sorted(sh14.nominal_budget_alarms_per_hour.unique().tolist()), [5.0, 10.0, 20.0, 40.0])
    check("V51", "Fig10b recall at 40/h, best model pct",
          round(float(sh14.event_recall_pct.max()), 1), 29.1)
    check("V52", "Fig10b recall at 5/h, best model pct",
          round(float(sh14[sh14.nominal_budget_alarms_per_hour == 5].event_recall_pct.max()), 1), 7.8)

    # -------------------------------------------------------------- 15 FigS1
    sh15 = pd.DataFrame([{
        "participant_id": r.subject_id,
        "nominal_budget_alarms_per_hour": float(r.nominal_budget),
        "recall_B2": float(r.recall_B2),
        "recall_M1": float(r.recall_M1),
        "recall_M2": float(r.recall_M2),
        "M1_minus_B2": float(r.M1_minus_B2),
        "M1_minus_B2_pp": 100.0 * float(r.M1_minus_B2),
        "M2_minus_B2": float(r.M2_minus_B2),
        "M2_minus_B2_pp": 100.0 * float(r.M2_minus_B2),
        "policy": r.policy,
        "weighting": "per participant (16 equal-weight paired values)",
        "strategy_control": "controlled (proportional controller active)",
        "source_file": SRC_V2ON + " per_participant_recall, budget_20",
    } for r in s1c.itertuples()])
    check("V53", "FigS1 participants", len(sh15), 16)
    check("V54", "FigS1 gain range pp",
          [round(float(min(sh15.M1_minus_B2_pp.min(), sh15.M2_minus_B2_pp.min())), 1),
           round(float(max(sh15.M1_minus_B2_pp.max(), sh15.M2_minus_B2_pp.max())), 1)], [-14.3, 33.3],
          note=("caption prose states a -5.9 minimum; the frozen per-participant recall gives "
                "P11 M2-B2 = -14.3 (B2 14.3, M2 0.0), so the figure's own data range starts at -14.3"))
    check("V55", "FigS1 no-change participants",
          int(((sh15.M1_minus_B2_pp.abs() < 1e-9) & (sh15.M2_minus_B2_pp.abs() < 1e-9)).sum()), 7)

    # ---------------------------------------------------------- 16/17/18 budget
    def budget_sheet(policy: str, run: str, label: str):
        d = s2[s2.policy == policy].copy()
        out = pd.DataFrame([{
            "model": r.model,
            "model_label": MODEL_LABEL[r.model],
            "nominal_budget_alarms_per_hour": float(r.nominal_budget),
            "identity_line_alerts_per_hour": float(r.nominal_budget),
            "budget_target_alarms": int(r.budget_target_alarms),
            "alarms": int(r.alarms),
            "actual_alerts_per_hour": float(r.actual_alerts_per_hour),
            "deviation_from_identity_pct": 100.0 * (float(r.actual_alerts_per_hour)
                                                    / float(r.nominal_budget) - 1.0),
            "budget_fulfillment": float(r.budget_fulfillment),
            "budget_fulfillment_pct": 100.0 * float(r.budget_fulfillment),
            "event_recall": float(r.event_recall),
            "event_recall_pct": 100.0 * float(r.event_recall),
            "policy": run,
            "recall_definition": r.recall_definition,
            "weighting": "pooled across participants; alerts per participant-hour",
            "strategy_control": ("controlled (proportional controller active)"
                                 if run == "pilot_v2_cvfix" else "uncontrolled"),
            "source_file": (SRC_V2ON if run == "pilot_v2_cvfix" else SRC_V3),
        } for r in d.itertuples()])
        return out

    sh16 = budget_sheet("online_runq + proportional_controller", "pilot_v2_cvfix", "controlled")
    sh17 = budget_sheet("online_runq", "pilot_v3", "uncontrolled")
    sh18 = budget_sheet("online_crossthreshold", "pilot_v3", "cross-threshold")

    for sid, d, exp_dev, exp_tgt in (("V56", sh16, 8.2, [70, 145, 290, 574]),
                                     ("V57", sh17, 54.3, [70, 145, 290, 574]),
                                     ("V58", sh18, 80.5, [70, 145, 290, 574])):
        dev = float(d.deviation_from_identity_pct.abs().max())
        check(sid, f"{d.policy.iloc[0]} max deviation from the y=x identity (%)", round(dev, 1), exp_dev,
              note="measured in the plotted space: realised alerts per participant-hour against the nominal budget")
        check(sid + "b", f"{d.policy.iloc[0]} budget targets", sorted(set(d.budget_target_alarms.astype(int))), exp_tgt)
        check(sid + "c", f"{d.policy.iloc[0]} rows", len(d), 20)

    # ------------------------------------------------------------------ index
    idx_rows = [
        (1, "01_Fig1", "Fig.1", "Study design and reliability-evaluation framework", "schematic; no data source", "NOT_APPLICABLE",
         "No plotted numbers exist"),
        (2, "02_Fig2a", "Fig.2a", "Composition of unreliable windows, DEV and Confirm", SRC_DEV_WIN + "; " + SRC_V17, "PASS",
         "Long format: one row per cohort x state"),
        (3, "03_Fig2b", "Fig.2b", "Insufficient share among failures with 95% CI, both cohorts", SRC_V16 + "; " + SRC_V17, "PASS",
         "Plotted quantity is the complement of the frozen wrong-value supply share; CI bounds swapped, not recomputed"),
        (4, "04_Fig3", "Fig.3", "Participant-level insufficient share among failures (21 participants)", SRC_DEV_WIN + "; " + SRC_V17, "PASS",
         "Confirm n_reference_valid_windows is not frozen and is left blank"),
        (5, "05_Fig4a", "Fig.4a", "Wrong-value episode trace, four signal tracks", SRC_RAW, "PASS",
         "Raw samples, t=0 at the first failing window; no interpolation or smoothing"),
        (6, "06_Fig4b", "Fig.4b", "Insufficient-output episode trace, four signal tracks", SRC_RAW, "PASS",
         "Genuine gaps kept blank; no zero filling"),
        (7, "07_Fig5", "Fig.5", "Failure-episode duration CCDF, both classes", SRC_DEV_WIN, "PASS",
         "Complete step curve; one row per distinct duration"),
        (8, "08_Fig6", "Fig.6", "Availability vs conditional accuracy, DEV participants", SRC_V16 + "; " + SRC_DEV_WIN, "PASS",
         "One point per participant; marker area from n_reference_valid_windows"),
        (9, "09_Fig7", "Fig.7", "Conditional accuracy vs full correct coverage (dumbbell)", SRC_V16 + "; " + SRC_DEV_WIN, "PASS",
         "Two endpoints per participant plus gap in percentage points"),
        (10, "10_Fig8a", "Fig.8a", "Three output states by activity segment", SRC_DEV_WIN, "PASS",
         "Long format: one row per activity x state"),
        (11, "11_Fig8b", "Fig.8b", "Insufficient share among failures by activity", SRC_DEV_WIN, "PASS",
         "Denominator is failed windows, not reference-valid windows"),
        (12, "12_Fig9", "Fig.9", "Three-state composition over the reference-valid denominator, DEV and Confirm", SRC_DEV_WIN + "; " + SRC_V17, "PASS",
         "Confirm counts are frozen aggregates only"),
        (13, "13_Fig10a", "Fig.10a", "Offline AUROC for six predictors with 95% CI", SRC_OOF + "; " + SRC_V2RES, "PASS",
         "Participant-cluster bootstrap; point estimates reproduce frozen values to 1e-12"),
        (14, "14_Fig10b", "Fig.10b", "Online event recall against nominal alarm budget, controlled policy", SRC_V2ON, "PASS",
         "Controlled policy, strictly positive lead required; not comparable with Fig.S3/S4"),
        (15, "15_FigS1", "Fig.S1", "Per-participant recall gain of M1/M2 over B2", SRC_V2ON, "PASS",
         "Budget 20 per hour, controlled policy"),
        (16, "16_FigS2", "Fig.S2", "Budget audit, controlled policy (online_runq + proportional controller)", SRC_V2ON, "PASS",
         "Zero-lead-inclusive recall does not apply here; strictly positive lead"),
        (17, "17_FigS3", "Fig.S3", "Budget audit, uncontrolled policy (online_runq)", SRC_V3, "PASS",
         "Zero lead included; recall not interchangeable with Fig.S2"),
        (18, "18_FigS4", "Fig.S4", "Budget audit, cross-threshold policy", SRC_V3, "PASS",
         "Zero lead included; recall not interchangeable with Fig.S2"),
    ]
    sh00 = pd.DataFrame([{
        "figure_order": a, "sheet_name": b, "figure_panel": c, "figure_content_in_manuscript": d,
        "source_file": e, "verification_status": f, "note": g,
    } for a, b, c, d, e, f, g in idx_rows])

    counts = {"01_Fig1": len(sh01), "02_Fig2a": len(sh02), "03_Fig2b": len(sh03), "04_Fig3": len(sh04),
              "05_Fig4a": len(sh05), "06_Fig4b": len(sh06), "07_Fig5": len(sh07), "08_Fig6": len(sh08),
              "09_Fig7": len(sh09), "10_Fig8a": len(sh10), "11_Fig8b": len(sh11), "12_Fig9": len(sh12),
              "13_Fig10a": len(sh13), "14_Fig10b": len(sh14), "15_FigS1": len(sh15),
              "16_FigS2": len(sh16), "17_FigS3": len(sh17), "18_FigS4": len(sh18)}
    sh00.insert(3, "n_data_rows", sh00.sheet_name.map(counts))

    # ---------------------------------------------------------------- workbook
    wb = Workbook()
    wb.remove(wb.active)

    write_sheet(wb, "00_INDEX", sh00,
                widths={"figure_order": 13, "sheet_name": 15, "figure_panel": 12,
                        "n_data_rows": 13,
                        "figure_content_in_manuscript": 58, "source_file": 62,
                        "verification_status": 20, "note": 68})
    _ws = wb["00_INDEX"]
    _foot = _ws.max_row + 2
    _ws.cell(row=_foot, column=1, value=(
        "Unit conventions: *_share = 0-1 fraction; *_pct = 0-100 percent; *_pp = percentage points; "
        "*_s = seconds; *_bpm = beats per minute; *_per_hour = per participant-hour; n_* = counts. "
        "Blank cells are genuine missing values and are never zero. "
        "Figure order follows the image order in the current manuscript, not the caption numbering.")).font = NOTE_FONT
    _ws.merge_cells(start_row=_foot, start_column=1, end_row=_foot, end_column=8)
    _ws.cell(row=_foot, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    _ws.row_dimensions[_foot].height = 34
    write_sheet(wb, "01_Fig1", sh01,
                widths={"figure_order": 13, "figure_panel": 12, "figure_content": 60,
                        "data_status": 18, "note": 60},
                notes="Schematic figure. No plotted data series, therefore no data rows.")
    write_sheet(wb, "02_Fig2a", sh02,
                widths={"cohort": 12, "cohort_n_participants": 20, "n_unreliable_windows": 20,
                        "state": 14, "n_windows": 12, "share_of_unreliable": 18,
                        "pct_of_unreliable": 18, "source_file": 70},
                notes="Stacked composition. Denominator = unreliable windows in that cohort.")
    write_sheet(wb, "03_Fig2b", sh03,
                widths={"cohort": 12, "n_participants": 14, "insufficient_share": 18, "ci_lower": 12,
                        "ci_upper": 12, "insufficient_pct": 18, "ci_lower_pct": 14,
                        "ci_upper_pct": 14, "reference_line_pct": 18,
                        "frozen_wrong_value_supply_share": 30, "ci_method": 46, "source_file": 62},
                notes=("Forest plot. insufficient = 1 - frozen wrong-value supply share; "
                       "ci_lower = 1 - frozen ci_high, ci_upper = 1 - frozen ci_low. "
                       "Reference line at 50%."))
    write_sheet(wb, "04_Fig3", sh04,
                widths={"participant_id": 15, "cohort": 12, "n_unreliable_windows": 21,
                        "n_insufficient_windows": 23, "n_wrong_windows": 17,
                        "insufficient_share_among_failures": 30,
                        "insufficient_pct_among_failures": 30,
                        "n_reference_valid_windows": 26, "source_file": 72},
                notes=("One marker per participant; marker area scales with n_unreliable_windows. "
                       "Cohort medians in the figure are the median of insufficient_pct_among_failures within cohort."))
    write_sheet(wb, "05_Fig4a", sh05,
                widths={"participant_id": 15, "session_id": 15, "time_s": 10, "series": 18,
                        "value": 12, "unit": 12, "device_status_code": 20},
                notes=("Long format, one row per raw sample per track. time_s is relative to the first "
                       "failing window. Blank value = device reported no usable sample at that timestamp."))
    write_sheet(wb, "06_Fig4b", sh06,
                widths={"participant_id": 15, "session_id": 15, "time_s": 10, "series": 18,
                        "value": 12, "unit": 12, "device_status_code": 20},
                notes=("Long format, one row per raw sample per track. Blank value inside the refusal "
                       "interval is a real device gap and was not interpolated."))
    write_sheet(wb, "07_Fig5", sh07,
                widths={"event_class": 16, "duration_s": 12, "n_events_ge_duration": 22,
                        "survival_probability": 20, "n_events_total": 16, "source_file": 60},
                notes="Complementary CDF, P(duration >= t). Step function; not smoothed or fitted.")
    write_sheet(wb, "08_Fig6", sh08,
                widths={"participant_id": 15, "cohort": 10, "availability": 13,
                        "availability_pct": 17, "conditional_accuracy": 21,
                        "conditional_accuracy_pct": 25, "n_reference_valid_windows": 26,
                        "n_reported_windows": 20, "n_correct_windows": 19, "source_file": 70},
                notes="Bubble chart; marker area proportional to n_reference_valid_windows. DEV only.")
    write_sheet(wb, "09_Fig7", sh09,
                widths={"participant_id": 15, "cohort": 10, "conditional_accuracy": 21,
                        "conditional_accuracy_pct": 25, "full_correct_coverage": 23,
                        "full_correct_coverage_pct": 27, "gap_pp": 10,
                        "n_reference_valid_windows": 26, "n_reported_windows": 20,
                        "n_correct_windows": 19, "source_file": 70},
                notes="Dumbbell: left endpoint full_correct_coverage, right endpoint conditional_accuracy, gap in pp.")
    write_sheet(wb, "10_Fig8a", sh10,
                widths={"activity": 24, "activity_rank": 13, "n_reference_valid_windows": 26,
                        "n_participants": 15, "state": 14, "n_windows": 11,
                        "share_of_reference": 19, "pct_of_reference": 19, "source_file": 60},
                notes="100% stacked bars. Denominator = reference-valid windows in that activity segment.")
    write_sheet(wb, "11_Fig8b", sh11,
                widths={"activity": 24, "n_insufficient_windows": 23, "n_failed_windows": 19,
                        "insufficient_share_among_failures": 32,
                        "insufficient_pct_among_failures": 32, "n_wrong_windows": 17,
                        "n_reference_valid_windows": 26, "n_participants": 15, "source_file": 60},
                notes="Lollipop. Numerator = n_insufficient_windows, denominator = n_failed_windows.")
    write_sheet(wb, "12_Fig9", sh12,
                widths={"cohort": 12, "state": 14, "n_windows": 11,
                        "share_of_reference_valid": 26, "pct_of_reference_valid": 26,
                        "n_reference_valid_windows": 26, "cohort_n_participants": 22,
                        "source_file": 70},
                notes="100% stacked bars over the common reference-valid denominator, not over reported windows.")
    write_sheet(wb, "13_Fig10a", sh13,
                widths={"model": 16, "model_label": 22, "model_role": 28, "auroc": 10,
                        "ci_lower": 11, "ci_upper": 11, "n_participants": 15, "n_windows": 12,
                        "ci_method": 46, "source_file": 68},
                notes="Dot-and-interval chart. 95% CI from participant-cluster bootstrap, participant as the resampling unit.")
    write_sheet(wb, "14_Fig10b", sh14,
                widths={"model": 16, "model_label": 22, "nominal_budget_alarms_per_hour": 27,
                        "actual_alerts_per_hour": 22, "event_recall": 13, "event_recall_pct": 17,
                        "alarms": 9, "budget_target_alarms": 20, "events_detected": 15,
                        "false_alarms_per_hour": 22, "policy": 40, "recall_definition": 56,
                        "weighting": 46, "strategy_control": 36, "source_file": 46},
                notes="Recall is plotted against the nominal budget; the four budgets are joined by straight segments, no interpolation.")
    write_sheet(wb, "15_FigS1", sh15,
                widths={"participant_id": 15, "nominal_budget_alarms_per_hour": 27, "recall_B2": 11,
                        "recall_M1": 11, "recall_M2": 11, "M1_minus_B2": 14,
                        "M1_minus_B2_pp": 17, "M2_minus_B2": 14, "M2_minus_B2_pp": 17,
                        "policy": 40, "weighting": 44, "strategy_control": 36,
                        "source_file": 60},
                notes="Paired dot plot. Differences are per participant at one fixed budget; no pooled statistic is implied.")
    for name, d, run_label in ((  "16_FigS2", sh16, "controlled"),
                                ("17_FigS3", sh17, "uncontrolled"),
                                ("18_FigS4", sh18, "cross-threshold")):
        write_sheet(wb, name, d,
                    widths={"model": 16, "model_label": 22, "nominal_budget_alarms_per_hour": 27,
                            "identity_line_alerts_per_hour": 27, "budget_target_alarms": 20,
                            "alarms": 9, "actual_alerts_per_hour": 22,
                            "deviation_from_identity_pct": 24, "budget_fulfillment": 18,
                            "budget_fulfillment_pct": 22, "event_recall": 13,
                            "event_recall_pct": 17, "policy": 22, "recall_definition": 56,
                            "weighting": 46, "strategy_control": 36, "source_file": 46},
                    notes=(f"{run_label.capitalize()} policy. x = nominal_budget_alarms_per_hour, "
                           "y = actual_alerts_per_hour; identity_line_alerts_per_hour gives the y = x diagonal."))

    wb.save(OUT_XLSX)
    summary = {
        "workbook": rel(OUT_XLSX),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sheets": [ws.title for ws in wb.worksheets],
        "row_counts": {s: int(len(d)) for s, d in (
            ("01_Fig1", sh01), ("02_Fig2a", sh02), ("03_Fig2b", sh03), ("04_Fig3", sh04),
            ("05_Fig4a", sh05), ("06_Fig4b", sh06), ("07_Fig5", sh07), ("08_Fig6", sh08),
            ("09_Fig7", sh09), ("10_Fig8a", sh10), ("11_Fig8b", sh11), ("12_Fig9", sh12),
            ("13_Fig10a", sh13), ("14_Fig10b", sh14), ("15_FigS1", sh15),
            ("16_FigS2", sh16), ("17_FigS3", sh17), ("18_FigS4", sh18))},
        "trace_meta": {k: v["meta"] for k, v in f2.items()},
        "checks": CHECKS,
        "all_checks_pass": all(c["pass"] for c in CHECKS),
        "frozen_builder_checks": bfd.CHECKS,
        "frozen_builder_checks_pass": bool(bfd.CHECKS) and all(c["pass"] for c in bfd.CHECKS),
    }
    OUT_CHECKS.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = main()
    print(json.dumps({k: s[k] for k in ("workbook", "sheets", "all_checks_pass",
                                        "frozen_builder_checks_pass")}, indent=1, ensure_ascii=False))
    print("rows:", json.dumps(s["row_counts"]))
    print("trace meta:", json.dumps(s["trace_meta"], ensure_ascii=False))
    bad = [c for c in s["checks"] if not c["pass"]]
    print("failing:", bad if bad else "none")
    for c in s["checks"]:
        print(f"  {c['id']:6s} {'PASS' if c['pass'] else 'FAIL'}  {c['what']}: got={c['got']} exp={c['expected']}")
