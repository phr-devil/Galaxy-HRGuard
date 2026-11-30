"""Build the figure source-data workbook for Galaxy-HRGuard v0.5.

Scope: data extraction only. No model training, no fitting, no threshold search,
no SEALED raw read, no modification of any frozen run.

Every number written here is either
  (a) read verbatim from a frozen artefact, or
  (b) recomputed with a frozen definition from an existing frozen table
      (endpoint_audit_windows.csv, pivot_features.csv, result_oof.csv),
      and then checked against the frozen value it is supposed to reproduce.

Determinism: no randomness except the participant-cluster bootstrap for the AUROC
interval, which uses a fixed seed recorded in the README sheet. Re-running this
script on the same inputs reproduces the same workbook content.

Usage:
    python figure_data/scripts/build_figure_data.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from sklearn.metrics import roc_auc_score

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "raw_dev_only"
EV = ROOT / "evidence"
OUT_XLSX = ROOT / "figure_data" / "Galaxy_HRGuard_Figure_Data.xlsx"
OUT_CHECKS = ROOT / "figure_data" / "figure_data_checks.json"

F_WINDOWS = EV / "pivot" / "endpoint_audit_windows.csv"
F_FEATURES = EV / "pivot" / "pivot_features.csv"
F_ENDPOINT = EV / "pivot" / "endpoint_audit.json"
F_OOF = EV / "pilot_v2_cvfix" / "pivot_pilot_v2_result_oof.csv"
F_V2RES = EV / "pilot_v2_cvfix" / "pivot_pilot_v2_result.json"
F_V2ON = EV / "pilot_v2_cvfix" / "pivot_pilot_v2_online.json"
F_V3VER = EV / "pilot_pivot" / "pilot_v3_verification.json"
F_V17 = ROOT / "V1_7_CONFIRMATION_RESULT.json"
F_V13 = ROOT / "V1_3_CLAIM_REVIEW.json"
F_V16DEV = EV / "v1_6" / "v1_6_dev_verify.json"
F_RAWAUDIT = EV / "raw_audit_dev.json"

# ------------------------------------------------------------------------- constants
WINDOW_MS, STRIDE_MS = 8000, 2000
TARGET_LEAD_MS = 10000             # frozen: T = [s+10 s, s+18 s), H = [s, s+8 s)
MIN_GOOD_HR = 4
ERROR_THRESHOLD_BPM = 10.0
EPISODE_MAX_GAP_MS = 2500          # frozen in audit_pivot_endpoint.episodes()
PURE_ACTIVE = ["walking", "jogging", "running"]
CLEAN_QUIET = ["baseline", "adaptation", "meditation-1", "meditation-2",
               "screen-reading", "mobile-typing"]
SEALED_EVALUABLE = ["P13", "P17", "P19", "P20", "P23"]
SEALED_AUTHORISED = ["P08", "P13", "P17", "P19", "P20", "P23"]
TRACE_PRE_MS, TRACE_POST_MS = 8000, 6000
SEED = 20261104
N_BOOT = 2000

MODELS = ["B0_persistence", "B1_best_rule", "B2_acc_motion",
          "M1_hr_acc", "M2_plus_ppg", "R_random"]
ONLINE_MODELS = ["B1_best_rule", "B2_acc_motion", "M1_hr_acc", "M2_plus_ppg", "R_random"]
BUDGETS = [5, 10, 20, 40]

CHECKS: list[dict] = []


def check(cid: str, what: str, got, expected, tol=0.0, note: str = "") -> bool:
    if isinstance(expected, (int, float)) and isinstance(got, (int, float)):
        ok = abs(float(got) - float(expected)) <= tol
    else:
        ok = got == expected
    CHECKS.append({"id": cid, "what": what, "got": got, "expected": expected,
                   "tolerance": tol, "pass": bool(ok), "note": note})
    return bool(ok)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------ frozen helpers
def episodes(windows: pd.DataFrame, flag: str) -> pd.DataFrame:
    """Frozen episode definition (audit_pivot_endpoint.episodes).

    A contiguous run of `flag` inside one participant x session, consecutive window
    starts no more than 2.5 s apart; duration = last start - first start + 8 s.
    Overlapping 8 s windows on a 2 s grid are therefore one event, not five.
    """
    out = []
    for (pid, sess), g in windows.groupby(["participant", "session"], sort=False):
        g = g.sort_values("start_ms")
        v = g[flag].to_numpy(dtype=bool)
        st = g.start_ms.to_numpy(dtype=float)
        i = 0
        while i < len(v):
            if v[i]:
                j = i + 1
                while j < len(v) and v[j] and (st[j] - st[j - 1]) <= EPISODE_MAX_GAP_MS:
                    j += 1
                sub = g.iloc[i:j]
                err = sub.error_bpm.mean() if sub.error_bpm.notna().any() else np.nan
                out.append({"participant": pid, "session": sess, "start_ms": float(st[i]),
                            "end_ms": float(st[j - 1] + WINDOW_MS), "n_windows": int(j - i),
                            "duration_s": float((st[j - 1] - st[i] + WINDOW_MS) / 1000.0),
                            "mean_error_bpm": float(err)})
                i = j
            else:
                i += 1
    return pd.DataFrame(out)


def sessions_from_events(ev: pd.DataFrame) -> list[tuple[str, int, int]]:
    """Frozen ENTER/EXIT pairing (probe_dev_windows.sessions_from_events)."""
    rows = []
    d = ev.copy()
    d["timestamp"] = pd.to_numeric(d["timestamp"], errors="coerce")
    d = d.dropna(subset=["timestamp"]).sort_values("timestamp")
    for _, g in d.groupby("session", sort=False):
        entering = []
        for _, v in g.iterrows():
            kind = str(v.status).upper()
            if kind == "ENTER":
                entering.append(int(v.timestamp))
            elif kind == "EXIT" and entering:
                start = entering.pop(0)
                end = int(v.timestamp)
                if end - start >= WINDOW_MS:
                    rows.append((str(v.session), start, end))
    return sorted(rows, key=lambda x: x[1])


def session_bounds(sess: list[tuple[str, int, int]], session: str, start_ms: float):
    hits = [(s, e) for (n, s, e) in sess if n == session and s <= start_ms < e]
    return hits[0] if hits else (None, None)


def clean(df: pd.DataFrame, timecol: str, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in (timecol, *cols):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = (out.dropna(subset=[timecol]).sort_values(timecol, kind="mergesort")
              .drop_duplicates(subset=[timecol], keep="last"))
    return out.reset_index(drop=True)


# ------------------------------------------------------------------- trace builder
def load_streams(sid: str, offset_ms: float):
    def rd(rel, cols):
        return pd.read_csv(RAW / sid / rel, usecols=cols, low_memory=False)

    ppg = clean(rd("GalaxyWatch/PPG.csv", ["timestamp", "ppg", "status"]), "timestamp", ["ppg", "status"])
    acc = clean(rd("GalaxyWatch/ACC.csv", ["timestamp", "x", "y", "z"]), "timestamp", ["x", "y", "z"])
    whr = clean(rd("GalaxyWatch/HR.csv", ["timestamp", "hr", "hrStatus"]), "timestamp", ["hr", "hrStatus"])
    pol = rd("PolarH10/HR.csv", ["phoneTimestamp", "hr"]).rename(columns={"phoneTimestamp": "timestamp"})
    pol = clean(pol, "timestamp", ["hr"])
    pol["timestamp"] = pol["timestamp"] + float(offset_ms)
    ev = pd.read_csv(RAW / sid / "Event.csv")
    return ppg, acc, whr, pol, ev


def slice_between(df: pd.DataFrame, t0: float, t1: float) -> pd.DataFrame:
    return df[(df.timestamp >= t0) & (df.timestamp <= t1)]


def build_trace(sid: str, offset_ms: float, t0: float, t1: float, origin: float) -> pd.DataFrame:
    """Long-format multi-track trace. Raw samples only: no interpolation, no resampling.

    time_s is measured from `origin` (the first sample of the failing target window).
    """
    ppg, acc, whr, pol, _ = load_streams(sid, offset_ms)
    rows = []

    p = slice_between(pol, t0, t1)
    valid = np.isfinite(p.hr.to_numpy(float)) & p.hr.between(40, 200).to_numpy()
    for (ts, hr), ok in zip(p[["timestamp", "hr"]].to_numpy(), valid):
        rows.append({"time_s": (ts - origin) / 1000.0, "signal": "polar_hr",
                     "value": float(hr) if ok else None, "unit": "bpm", "status_flag": None})

    h = slice_between(whr, t0, t1)
    hv = h[["timestamp", "hr", "hrStatus"]].to_numpy()
    for ts, hr, st in hv:
        ok = (st == 1) and np.isfinite(hr) and 40 <= hr <= 200
        rows.append({"time_s": (ts - origin) / 1000.0, "signal": "galaxy_hr",
                     "value": float(hr) if ok else None, "unit": "bpm", "status_flag": int(st)})
        rows.append({"time_s": (ts - origin) / 1000.0, "signal": "galaxy_hr_status",
                     "value": int(st), "unit": "code", "status_flag": int(st)})

    g = slice_between(ppg, t0, t1)
    for ts, v, st in g[["timestamp", "ppg", "status"]].to_numpy():
        ok = (st == 0) and np.isfinite(v)
        rows.append({"time_s": (ts - origin) / 1000.0, "signal": "ppg",
                     "value": float(v) if ok else None, "unit": "adc_counts",
                     "status_flag": int(st)})

    a = slice_between(acc, t0, t1)
    mag = np.sqrt((a[["x", "y", "z"]].to_numpy(float) ** 2).sum(axis=1))
    for ts, m in zip(a.timestamp.to_numpy(float), mag):
        rows.append({"time_s": (ts - origin) / 1000.0, "signal": "acc_magnitude",
                     "value": float(m) if np.isfinite(m) else None,
                     "unit": "m/s^2", "status_flag": None})

    out = pd.DataFrame(rows)
    out["time_s"] = out["time_s"].round(3)
    order = {s: i for i, s in enumerate(["galaxy_hr", "galaxy_hr_status", "polar_hr",
                                         "ppg", "acc_magnitude"])}
    out["_o"] = out.signal.map(order)
    out = out.sort_values(["time_s", "_o"]).drop(columns="_o").reset_index(drop=True)
    return out


def pick_episode(eps: pd.DataFrame, sess_map: dict, target_s: float,
                 cohort_median_error: float | None = None):
    """Deterministic pick of one representative episode.

    Candidates: duration equal to the class median, with >=8 s / >=6 s of session
    context around the failing window. Among them
      - wrong-value class: the episode whose mean error is closest to the cohort
        median error of that class (representative, not the largest);
      - refusal class: earliest by (participant, session, start), because error is
        undefined there.
    Tie-break is always (participant, session, start_ms). Falls back to relaxing the
    context requirement, never to hand selection.
    """
    cand = eps[eps.duration_s == target_s].copy()
    keep = []
    for r in cand.itertuples():
        s0, s1 = session_bounds(sess_map[r.participant], r.session, r.start_ms)
        if s0 is None:
            continue
        ctx_ok = ((r.start_ms - s0) >= TRACE_PRE_MS and (s1 - r.end_ms) >= TRACE_POST_MS)
        keep.append((r.participant, r.session, r.start_ms, s0, s1,
                     getattr(r, "mean_error_bpm", np.nan), ctx_ok))
    if not keep:
        raise RuntimeError(f"no episode of duration {target_s} s found")

    def key(x):
        dist = abs(x[5] - cohort_median_error) if (cohort_median_error is not None
                                                   and np.isfinite(cohort_median_error)
                                                   and np.isfinite(x[5])) else 0.0
        return (not x[6], dist, x[0], x[2])

    keep.sort(key=key)
    return keep[0][:5]


# ------------------------------------------------------------------ sheet builders
def sheet_f2(windows, eps, sess_map, offsets):
    out = {}
    median_err = float(windows.loc[windows.y_error == 1, "error_bpm"].median())
    for cls, flag, tag in (("wrong_value", "y_error", "F2A_WrongTrace"),
                           ("refused", "y_missing", "F2B_MissingTrace")):
        med = float(eps[flag].duration_s.median())
        ref_err = median_err if flag == "y_error" else None
        pid, session, start, s0, s1 = pick_episode(eps[flag], sess_map, med, ref_err)
        row = eps[flag][(eps[flag].participant == pid) & (eps[flag].session == session)
                        & (eps[flag].start_ms == start)].iloc[0]
        ep_start = float(row.start_ms)      # first failing 8 s window (state is concurrent)
        ep_end = float(row.end_ms)          # last failing 8 s window ends
        t0 = max(float(s0), ep_start - TRACE_PRE_MS)
        t1 = min(float(s1), ep_end + TRACE_POST_MS)
        tr = build_trace(pid, offsets[pid], t0, t1, ep_start)
        out[tag] = {
            "df": tr,
            "meta": {"participant": pid, "session": session,
                     "episode_start_ms": ep_start, "episode_end_ms": ep_end,
                     "duration_s": float(row.duration_s), "n_windows": int(row.n_windows),
                     "episode_mean_error_bpm": (float(row.mean_error_bpm)
                                                if np.isfinite(row.mean_error_bpm) else None),
                     "trace_t0_ms": t0, "trace_t1_ms": t1,
                     "class_median_duration_s": med, "event_class": cls,
                     "offset_ms": offsets[pid], "rows": int(len(tr))},
        }
    return out


def sheet_f2c(eps):
    frames = []
    for cls, flag in (("refused", "y_missing"), ("wrong_value", "y_error")):
        d = eps[flag].duration_s.to_numpy(float)
        grid = np.unique(d)
        n = len(d)
        frames.append(pd.DataFrame({
            "event_class": cls,
            "duration_s": grid,
            "n_events_ge_duration": [int((d >= g).sum()) for g in grid],
            "survival_fraction": [float((d >= g).mean()) for g in grid],
            "n_events_total": n,
        }))
    return pd.concat(frames, ignore_index=True)


def sheet_f3(by_part, v13, v17, dev):
    dev_pp = dev["per_participant"]
    dev_e1 = dev["dev_criteria"]["E1_pooled_supply_share"]
    dev_n_wrong, dev_n_ref = 726, 2723
    dev_total = dev_n_wrong + dev_n_ref
    sea_wrong, sea_ref = 147, 1066
    sea_total = sea_wrong + sea_ref

    f3a = pd.DataFrame([
        {"cohort": "DEV", "cohort_n_subjects": 16,
         "refused_pct": dev_n_ref / dev_total, "wrong_pct": dev_n_wrong / dev_total,
         "n_refused": dev_n_ref, "n_wrong": dev_n_wrong, "n_failed": dev_total},
        {"cohort": "SEALED_CONFIRMATION", "cohort_n_subjects": 5,
         "refused_pct": sea_ref / sea_total, "wrong_pct": sea_wrong / sea_total,
         "n_refused": sea_ref, "n_wrong": sea_wrong, "n_failed": sea_total},
    ])

    rows = []
    for sid, v in sorted(dev_pp.items()):
        rows.append({"cohort": "DEV", "subject_id": sid,
                     "refused_pct": v["n_refused"] / v["n_unreliable"],
                     "n_failed": v["n_unreliable"], "n_refused": v["n_refused"],
                     "n_wrong": v["n_wrong"], "n_reference": v["n_windows"]})
    e1 = v17["primary_estimand_E1"]
    ind = v17["independent_recomputation"]["checks"][4]["ledger"]
    for sid in SEALED_EVALUABLE:
        w, rf = ind[sid]
        rows.append({"cohort": "SEALED_CONFIRMATION", "subject_id": sid,
                     "refused_pct": rf / (w + rf), "n_failed": w + rf,
                     "n_refused": rf, "n_wrong": w, "n_reference": None})
    f3b = pd.DataFrame(rows)

    f3c = pd.DataFrame([
        {"cohort": "DEV", "estimate": dev_e1["point_estimate"],
         "ci_low": dev_e1["ci95"][0], "ci_high": dev_e1["ci95"][1],
         "threshold": 0.50, "n_subjects": 16,
         "ci_method": "participant-cluster bootstrap (frozen DEV verification, full precision)",
         "ci_alt_record": str(v13["the_three_boundaries_measured"]["supply_boundary"]
                              ["wrong_value_share_ci95_participant_bootstrap"]),
         "source": "evidence/v1_6/v1_6_dev_verify.json dev_criteria.E1_pooled_supply_share; the v1.3 record holds a slightly different bootstrap realisation of the same quantity"},
        {"cohort": "SEALED_CONFIRMATION", "estimate": e1["point_estimate"],
         "ci_low": e1["ci95_participant_cluster_bootstrap"][0],
         "ci_high": e1["ci95_participant_cluster_bootstrap"][1],
         "threshold": 0.50, "n_subjects": 5,
         "ci_method": "participant-cluster bootstrap, 5 evaluable participants",
         "ci_alt_record": str(v17["independent_recomputation"]["bootstrap"]["independent_ci95"]),
         "source": "V1_7_CONFIRMATION_RESULT.json primary_estimand_E1; alt = independent implementation, different RNG"},
    ])
    return f3a, f3b, f3c


def sheet_f4(windows, v17, dev):
    g = windows.groupby("session")
    rows = []
    for act, d in g:
        n = len(d)
        rows.append({"activity": act, "n_reference": n,
                     "n_correct": int(n - d.y_unreliable.sum()),
                     "n_wrong": int(d.y_error.sum()),
                     "n_missing": int(d.y_missing.sum()),
                     "n_subjects": int(d.participant.nunique())})
    f4a = pd.DataFrame(rows)
    f4a["correct_pct"] = f4a.n_correct / f4a.n_reference
    f4a["wrong_pct"] = f4a.n_wrong / f4a.n_reference
    f4a["missing_pct"] = f4a.n_missing / f4a.n_reference
    f4a["unreliable_pct"] = f4a.n_missing.add(f4a.n_wrong) / f4a.n_reference
    f4a = f4a.sort_values("unreliable_pct", ascending=False).reset_index(drop=True)
    f4a.insert(0, "rank", np.arange(1, len(f4a) + 1))

    f4b = f4a[["activity", "n_missing", "n_wrong", "n_reference", "n_subjects"]].copy()
    f4b["refused_among_failures"] = f4b.n_missing / (f4b.n_missing + f4b.n_wrong).replace(0, np.nan)
    f4b["n_failed"] = f4b.n_missing + f4b.n_wrong
    f4b = f4b[["activity", "refused_among_failures", "n_failed", "n_subjects",
               "n_missing", "n_wrong", "n_reference"]]

    def logodds(bad, n):
        return float(np.log((bad + 0.5) / (n - bad + 0.5)))

    dev_delta = dev["estimates"]["E2_within_person_activity_gradient_raw"]["per_participant"]
    rows = []
    for sid, d in windows.groupby("participant"):
        rep = d[d.watch_ok]                      # frozen: conditioned on a reported value
        a = rep[rep.session.isin(PURE_ACTIVE)]
        b = rep[rep.session.isin(CLEAN_QUIET)]
        va = logodds(float(a.bad10.sum()), len(a)) if len(a) else np.nan
        vb = logodds(float(b.bad10.sum()), len(b)) if len(b) else np.nan
        rows.append({"cohort": "DEV", "subject_id": sid,
                     "condition_A": "pure_active(walking/jogging/running)",
                     "condition_B": "clean_quiet(baseline/adaptation/meditation-1/meditation-2/screen-reading/mobile-typing)",
                     "value_A": va, "value_B": vb,
                     "delta_logodds": dev_delta[sid],
                     "n_A": len(a), "n_B": len(b),
                     "n_wrong_A": int(a.bad10.sum()), "n_wrong_B": int(b.bad10.sum()),
                     "thin_cell": int(min(len(a), len(b)) < 30),
                     "source": "delta from evidence/v1_6/v1_6_dev_verify.json; value_A/value_B recomputed from endpoint_audit_windows.csv so that value_A - value_B reproduces the frozen delta"})
    for sid, dv in v17["secondary_descriptive"]["E2_within_person_activity_gradient"]["per_participant"].items():
        rows.append({"cohort": "SEALED_CONFIRMATION", "subject_id": sid,
                     "condition_A": "pure_active(walking/jogging/running)",
                     "condition_B": "clean_quiet(baseline/adaptation/meditation-1/meditation-2/screen-reading/mobile-typing)",
                     "value_A": None, "value_B": None, "delta_logodds": dv,
                     "n_A": None, "n_B": None, "n_wrong_A": None, "n_wrong_B": None,
                     "thin_cell": None,
                     "source": "V1_7_CONFIRMATION_RESULT.json E2 per_participant (delta only; condition values were never frozen)"})
    f4c = pd.DataFrame(rows)
    return f4a, f4b, f4c


def sheet_f5(dev_pp, windows):
    rows = [{"cohort": "DEV", "n_correct": 24924 - 3449, "n_wrong": 726,
             "n_missing": 2723, "n_reference": 24924},
            {"cohort": "SEALED_CONFIRMATION", "n_correct": 7713 - 1213, "n_wrong": 147,
             "n_missing": 1066, "n_reference": 7713}]
    f5a = pd.DataFrame(rows)
    for c in ("n_correct", "n_wrong", "n_missing"):
        f5a[c + "_pct"] = f5a[c] / f5a.n_reference

    rows = []
    for sid, v in sorted(dev_pp.items()):
        n_ref, n_rep = v["n_windows"], v["n_A"]
        n_ok = n_rep - v["n_wrong"]
        rows.append({"cohort": "DEV", "subject_id": sid,
                     "availability": n_rep / n_ref,
                     "conditional_accuracy": n_ok / n_rep if n_rep else np.nan,
                     "full_correct_coverage": n_ok / n_ref,
                     "n_reference": n_ref, "n_reported": n_rep, "n_correct": n_ok})
    f5b = pd.DataFrame(rows).sort_values("availability").reset_index(drop=True)

    f5c = f5b[["cohort", "subject_id", "conditional_accuracy", "full_correct_coverage",
               "n_reference", "n_reported", "n_correct"]].copy()
    f5c["gap_pp"] = f5c.conditional_accuracy - f5c.full_correct_coverage
    return f5a, f5b, f5c


def bootstrap_auroc(y, s, groups):
    rng = np.random.default_rng(SEED)
    uniq = np.array(sorted(set(groups)))
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(N_BOOT):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx[g] for g in pick])
        yy, ss = y[ii], s[ii]
        if yy.min() == yy.max() or np.all(ss == ss[0]):
            vals.append(0.5)
            continue
        vals.append(roc_auc_score(yy, ss))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def sheet_s1(oof, v2res, v2on):
    y = oof.t_unreliable.to_numpy(bool)
    groups = oof.participant.to_numpy()
    rows = []
    for m in MODELS:
        s = oof["score_" + m].to_numpy(float)
        pt = float(roc_auc_score(y, s))
        lo, hi = bootstrap_auroc(y, s, groups)
        rows.append({"model": m, "auroc": pt, "ci_low": lo, "ci_high": hi,
                     "n_subjects": int(len(set(groups))), "n_windows": int(len(oof)),
                     "ci_method": f"participant-cluster bootstrap, {N_BOOT} reps, seed {SEED}",
                     "frozen_auroc": v2res["summary"][m]["onset_window_AUROC"]})
    s1a = pd.DataFrame(rows)

    rows = []
    for m in ONLINE_MODELS:
        for b in BUDGETS:
            c = v2on["online"][m][f"budget_{b}"]
            rows.append({"model": m, "nominal_budget": float(b),
                         "actual_alerts_per_hour": c["alarms_per_hour"],
                         "event_recall": c["event_recall"],
                         "alarms": c["alarms"], "budget_target_alarms": c["budget_target_alarms"],
                         "events_detected": c["events_detected"],
                         "false_alarms_per_hour": c["false_alarms_per_hour"],
                         "policy": "online_runq + proportional_controller",
                         "recall_definition": "detections with strictly positive lead / all onset episodes"})
    s1b = pd.DataFrame(rows)

    rows = []
    for sid in sorted(v2on["online"]["B2_acc_motion"]["budget_20"]["per_participant_recall"]):
        r = {m: v2on["online"][m]["budget_20"]["per_participant_recall"][sid] for m in ONLINE_MODELS}
        rows.append({"subject_id": sid, "M1_minus_B2": r["M1_hr_acc"] - r["B2_acc_motion"],
                     "M2_minus_B2": r["M2_plus_ppg"] - r["B2_acc_motion"],
                     "recall_M1": r["M1_hr_acc"], "recall_M2": r["M2_plus_ppg"],
                     "recall_B2": r["B2_acc_motion"], "nominal_budget": 20.0,
                     "policy": "online_runq + proportional_controller"})
    s1c = pd.DataFrame(rows)
    return s1a, s1b, s1c


def sheet_s2(v2on, v3ver):
    # frozen: the v3 accounting block stores the monitored subject-hours; every v3 cell back-solves to it
    hours = float(v3ver["2b_alarm_accounting_v3"]["total_participant_hours"])
    rows = []
    for m in ONLINE_MODELS:
        for b in BUDGETS:
            c = v2on["online"][m][f"budget_{b}"]
            rows.append({"policy": "online_runq + proportional_controller",
                         "run": "pilot_v2_cvfix", "model": m, "nominal_budget": float(b),
                         "actual_alerts_per_hour": c["alarms_per_hour"],
                         "event_recall": c["event_recall"], "alarms": c["alarms"],
                         "budget_target_alarms": c["budget_target_alarms"],
                         "budget_fulfillment": c["alarms"] / c["budget_target_alarms"],
                         "recall_definition": "strict positive lead only"})
    for view in ("online_runq", "online_crossthreshold"):
        for m in ONLINE_MODELS:
            for b in BUDGETS:
                c = v3ver["4_deployment_views"]["views"][view][m][f"budget_{b}"]
                # frozen per-participant budget sum (sum of round(budget x that participant's hours)),
                # not a reconstruction from the rounded 14.38 h total: 70/145/290/574 at 5/10/20/40 per h
                target = int(v3ver["2b_alarm_accounting_v3"]["by_budget"][f"budget_{b}"]
                             ["participant_budget_sum"])
                rows.append({"policy": view, "run": "pilot_v3",
                             "model": m, "nominal_budget": float(b),
                             "actual_alerts_per_hour": c["alarms"] / hours,
                             "event_recall": c["episode_recall"], "alarms": c["alarms"],
                             "budget_target_alarms": target,
                             "budget_fulfillment": c["alarms"] / target,
                             "recall_definition": "onset episode detected within [t, t+10 s], zero lead included"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- excel glue
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
HEAD_FONT = Font(bold=True, color="FFFFFF", size=10)
THIN = Side(style="thin", color="BFBFBF")
PCT_COLS = {"refused_pct", "wrong_pct", "missing_pct", "correct_pct", "unreliable_pct",
            "survival_fraction", "availability", "conditional_accuracy",
            "full_correct_coverage", "refused_among_failures", "budget_fulfillment",
            "estimate", "ci_low", "ci_high", "event_recall", "gap_pp",
            "n_correct_pct", "n_wrong_pct", "n_missing_pct"}


def write_sheet(wb: Workbook, name: str, df: pd.DataFrame, widths=None, notes=None,
                pct_cols=None):
    ws = wb.create_sheet(name)
    pct_cols = set(PCT_COLS) if pct_cols is None else pct_cols
    cols = list(df.columns)
    for j, c in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=j, value=str(c))
        cell.fill = HEAD_FILL
        cell.font = HEAD_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = Border(bottom=THIN)
    for i, rec in enumerate(df.itertuples(index=False), start=2):
        for j, v in enumerate(rec, start=1):
            if isinstance(v, float) and not np.isfinite(v):
                v = None
            cell = ws.cell(row=i, column=j, value=v)
            cell.font = Font(size=10)
            col = cols[j - 1]
            if col in pct_cols and isinstance(v, (int, float)):
                cell.number_format = "0.0%"
            elif isinstance(v, float):
                cell.number_format = "0.000"
            elif isinstance(v, (np.floating,)):
                cell.number_format = "0.000"
    ws.freeze_panes = "A2"
    ws.row_dimensions[1].height = 30
    for j, c in enumerate(cols, start=1):
        w = (widths or {}).get(c, 14)
        ws.column_dimensions[get_column_letter(j)].width = w
    return ws


def main() -> dict:
    windows = pd.read_csv(F_WINDOWS)
    by_part = json.loads(F_ENDPOINT.read_text(encoding="utf-8"))["by_participant"]
    v17 = json.loads(F_V17.read_text(encoding="utf-8"))
    v13 = json.loads(F_V13.read_text(encoding="utf-8"))
    v2res = json.loads(F_V2RES.read_text(encoding="utf-8"))
    v2on = json.loads(F_V2ON.read_text(encoding="utf-8"))
    v3ver = json.loads(F_V3VER.read_text(encoding="utf-8"))
    dev = json.loads(F_V16DEV.read_text(encoding="utf-8"))
    oof = pd.read_csv(F_OOF)
    audit = json.loads(F_RAWAUDIT.read_text(encoding="utf-8"))
    offsets = {s: v["time_alignment"]["selected_offset_ms"]
               for s, v in audit["subjects"].items() if v.get("state") == "READY_FOR_WINDOW_CHECK"}

    # ---------------------------------------------------------------- checks (input)
    check("C1", "DEV reference-valid windows", len(windows), 24924)
    check("C2", "DEV wrong-value windows", int(windows.y_error.sum()), 726)
    check("C3", "DEV refused windows", int(windows.y_missing.sum()), 2723)
    check("C4", "DEV failed = wrong + refused", int(windows.y_unreliable.sum()), 3449)
    check("C5", "SEALED wrong + refused = E1 denominator", 147 + 1066, 1213)
    check("C6", "SEALED E1 point estimate", 147 / 1213,
          v17["primary_estimand_E1"]["point_estimate"], 1e-12)
    check("C7", "DEV supply share", 726 / 3449,
          v13["the_three_boundaries_measured"]["supply_boundary"]["wrong_value_share_of_unreliable"], 1e-9)
    check("C8", "DEV two frozen bootstrap realisations of the same quantity agree within 0.002",
          float(max(abs(dev["dev_criteria"]["E1_pooled_supply_share"]["ci95"][i] - b)
                    for i, b in enumerate(v13["the_three_boundaries_measured"]["supply_boundary"]
                                          ["wrong_value_share_ci95_participant_bootstrap"]))),
          0.0, 0.002,
          note="they are different random realisations, not a rounding difference; F3C reports both")
    check("C9", "DEV participants in window table", int(windows.participant.nunique()), 16)
    check("C10", "SEALED participants never appear in DEV table",
          len(set(windows.participant) & set(SEALED_AUTHORISED)), 0)
    check("C11", "OOF rows reproduce frozen AUROC for M2",
          float(roc_auc_score(oof.t_unreliable.to_numpy(bool),
                              oof["score_M2_plus_ppg"].to_numpy(float))),
          v2res["summary"]["M2_plus_ppg"]["onset_window_AUROC"], 1e-12)

    eps = {"y_error": episodes(windows, "y_error"),
           "y_missing": episodes(windows, "y_missing"),
           "y_unreliable": episodes(windows, "y_unreliable")}
    check("C12", "error episodes", len(eps["y_error"]), 135)
    check("C13", "refused episodes", len(eps["y_missing"]), 195)
    check("C14", "refused episode median duration (s)", float(eps["y_missing"].duration_s.median()), 20.0)
    check("C15", "error episode median duration (s)", float(eps["y_error"].duration_s.median()), 12.0)

    sess_map = {}
    for sid in sorted(windows.participant.unique()):
        sess_map[sid] = sessions_from_events(pd.read_csv(RAW / sid / "Event.csv"))

    f2 = sheet_f2(windows, eps, sess_map, offsets)
    f2c = sheet_f2c(eps)
    F2_ERR = {"median": float(windows.loc[windows.y_error == 1, "error_bpm"].median()),
              "q25": float(windows.loc[windows.y_error == 1, "error_bpm"].quantile(0.25)),
              "q75": float(windows.loc[windows.y_error == 1, "error_bpm"].quantile(0.75))}

    f3a, f3b, f3c = sheet_f3(by_part, v13, v17, dev)
    f4a, f4b, f4c = sheet_f4(windows, v17, dev)
    f5a, f5b, f5c = sheet_f5(dev["per_participant"], windows)
    s1a, s1b, s1c = sheet_s1(oof, v2res, v2on)
    s2 = sheet_s2(v2on, v3ver)

    # ------------------------------------------------------------ checks (internal)
    check("C16", "F3A DEV failed equals F3B DEV n_failed sum",
          int(f3b[f3b.cohort == "DEV"].n_failed.sum()), 3449)
    check("C17", "F3B SEALED failed sum", int(f3b[f3b.cohort == "SEALED_CONFIRMATION"].n_failed.sum()), 1213)
    check("C18", "F4A counts sum to DEV universe", int(f4a.n_reference.sum()), 24924)
    check("C19", "F4A correct + wrong + missing = reference",
          int((f4a.n_correct + f4a.n_wrong + f4a.n_missing - f4a.n_reference).abs().sum()), 0)
    check("C20", "F5A DEV reference matches F4A total", int(f5a.n_reference.iloc[0]), 24924)
    check("C21", "F5A DEV three states sum to reference",
          int(f5a.n_correct.iloc[0] + f5a.n_wrong.iloc[0] + f5a.n_missing.iloc[0]), 24924)
    check("C22", "F5B n_reference sum equals F5A DEV", int(f5b.n_reference.sum()), 24924)
    check("C23", "F5B n_correct sum equals F5A DEV", int(f5b.n_correct.sum()), 21475)
    check("C24", "F5B n_reported - n_correct equals wrong", int(f5b.n_reported.sum() - f5b.n_correct.sum()), 726)
    check("C25", "F5C rows equal DEV participants", len(f5c), 16)
    check("C26", "F5C conditional accuracy >= full coverage for every subject",
          bool((f5c.gap_pp >= -1e-12).all()), True)
    check("C27", "S1A AUROC matches frozen for every model",
          float((s1a.auroc - s1a.frozen_auroc).abs().max()), 0.0, 1e-12)
    check("C28", "S1C subject count", len(s1c), 16)
    check("C29", "S2 controlled policy target 20/h", int(s2[(s2.policy.str.startswith("online_runq + prop"))
                                                           & (s2.nominal_budget == 20)
                                                           & (s2.model == "B2_acc_motion")].budget_target_alarms.iloc[0]), 290)
    implied = []
    for view in ("online_runq", "online_crossthreshold"):
        for m in ONLINE_MODELS:
            for b in BUDGETS:
                c = v3ver["4_deployment_views"]["views"][view][m][f"budget_{b}"]
                if c["false_alarms_per_hour"]:
                    implied.append(round(c["false_alarms"] / c["false_alarms_per_hour"], 2))
    check("C29b", "v3 monitored hours recover to one value (14.38) from every v3 cell",
          sorted(set(implied)), [14.38], note="used to convert v3 alarm counts to alerts per hour; no hours field is stored in v3")
    v3_targets = {int(v["participant_budget_sum"]) for k, v in
                  v3ver["2b_alarm_accounting_v3"]["by_budget"].items()}
    check("C41", "S2 v3 budget targets are the frozen per-participant sums",
          sorted(set(s2[s2.run == "pilot_v3"].budget_target_alarms.astype(int))), sorted(v3_targets),
          note="70/145/290/574 at 5/10/20/40 per h; a reconstruction from the rounded 14.38 h total would give 72/144/288/575")
    check("C30", "F2 trace rows present", all(f2[k]["meta"]["rows"] > 0 for k in f2), True)
    check("C31", "F2A has a reported (non-blank) galaxy HR", int(f2["F2A_WrongTrace"]["df"]
          .query("signal=='galaxy_hr'").value.notna().sum()) > 0, True)
    tr_b = f2["F2B_MissingTrace"]["df"]
    dur_b = f2["F2B_MissingTrace"]["meta"]["duration_s"]
    gh = tr_b[(tr_b.signal == "galaxy_hr") & (tr_b.time_s >= 0) & (tr_b.time_s <= dur_b)]
    vt = gh.loc[gh.value.notna(), "time_s"].to_numpy(float)
    per_win = [int(((vt >= s) & (vt < s + 8)).sum()) for s in np.arange(0, dur_b - 8 + 0.1, 2.0)]
    check("C32", "F2B: no 8 s window inside the refusal reaches MIN_GOOD_HR=4 valid samples",
          int(max(per_win)), 3, note=f"per-window valid counts {per_win}; stranded single samples are visible but never 4 in 8 s")
    tr_a = f2["F2A_WrongTrace"]["df"]
    dur_a = f2["F2A_WrongTrace"]["meta"]["duration_s"]
    gha = tr_a[(tr_a.signal == "galaxy_hr") & (tr_a.time_s >= 0) & (tr_a.time_s <= dur_a)]
    pa = tr_a[(tr_a.signal == "polar_hr") & (tr_a.time_s >= 0) & (tr_a.time_s <= dur_a)]
    err = abs(float(gha.value.median()) - float(pa.value.mean()))
    check("C33", "F2A: the reported error inside the failing window exceeds 10 bpm",
          bool(err > ERROR_THRESHOLD_BPM), True,
          note=f"|median(watch) - mean(polar)| = {err:.1f} bpm")
    check("C34", "F2C survival starts at 1.0 for each class",
          bool(f2c.groupby("event_class").survival_fraction.max().eq(1.0).all()), True)
    dev_f4c = f4c[f4c.cohort == "DEV"]
    check("C35", "F4C DEV positive deltas", int((dev_f4c.delta_logodds > 0).sum()), 14)
    check("C36", "F4C SEALED deltas reproduce frozen E2 mean",
          round(float(f4c[f4c.cohort == "SEALED_CONFIRMATION"].delta_logodds.mean()), 9),
          round(v17["secondary_descriptive"]["E2_within_person_activity_gradient"]["point"], 9))
    check("C37", "F4C DEV delta reproduces the frozen per-subject value",
          float((dev_f4c.value_A - dev_f4c.value_B - dev_f4c.delta_logodds).abs().max()), 0.0, 1e-12)
    check("C38", "F4C DEV positive fraction matches frozen E2b",
          float((dev_f4c.delta_logodds > 0).mean()),
          dev["estimates"]["E2b_positive_gradient_fraction"], 1e-12)
    dv = {r["participant"]: (r["windows"], r["missing"], r["error"]) for r in by_part}
    check("C39", "DEV per-subject counts agree between dev_verify and endpoint_audit",
          all(dv[s] == (v["n_windows"], v["n_refused"], v["n_wrong"])
              for s, v in dev["per_participant"].items()), True)
    dev_rows = f3b[f3b.cohort == "DEV"].set_index("subject_id")
    check("C40", "F3B DEV supply_share reproduces frozen per-subject value",
          float(max(abs(dev_rows.loc[s, "n_wrong"] / dev_rows.loc[s, "n_failed"] - v["supply_share"])
                    for s, v in dev["per_participant"].items())), 0.0, 1e-12)

    # ------------------------------------------------------------------ workbook
    wb = Workbook()
    wb.remove(wb.active)

    readme = pd.DataFrame([
        {"item": "workbook", "value": "Galaxy-HRGuard v0.5 figure source data"},
        {"item": "generated_utc", "value": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
        {"item": "script", "value": "figure_data/scripts/build_figure_data.py"},
        {"item": "sheet_count_data", "value": "16 (F2A-F2C, F3A-F3C, F4A-F4C, F5A-F5C, S1A-S1C, S2)"},
        {"item": "figure_1", "value": "not produced (algorithm schematic, no data)"},
        {"item": "units_time", "value": "seconds relative to the episode start (F2A/F2B) or duration in seconds (F2C)"},
        {"item": "ratios", "value": "stored as 0-1 fractions with percent display format"},
        {"item": "no_smoothing", "value": "F2A/F2B are raw samples; blank cells are real device gaps, never interpolated"},
        {"item": "F2A_representativeness", "value": f"cohort |error| over 726 wrong-value windows: median {F2_ERR['median']:.2f} bpm, IQR {F2_ERR['q25']:.2f}-{F2_ERR['q75']:.2f}; selected episode mean {f2['F2A_WrongTrace']['meta']['episode_mean_error_bpm']:.2f} bpm over {f2['F2A_WrongTrace']['meta']['n_windows']} windows"},
        {"item": "F2B_representativeness", "value": f"refusal episode {f2['F2B_MissingTrace']['meta']['duration_s']:.0f} s spanning {f2['F2B_MissingTrace']['meta']['n_windows']} consecutive windows ({f2['F2B_MissingTrace']['meta']['participant']}, {f2['F2B_MissingTrace']['meta']['session']}); isolated valid samples remain visible but no 8 s window reaches 4 of them"},
        {"item": "event_definition", "value": "contiguous run within participant x session, window starts <=2.5 s apart; duration = last start - first start + 8 s"},
        {"item": "label_geometry", "value": "a row's state labels describe the same 8 s window [s, s+8); the model's predictive task looks the label up at start_ms+10 s, so F2A/F2B show the failing window itself, t=0 at its first sample"},
        {"item": "trace_selection", "value": "class-median duration episode (wrong value 12 s, refusal 20 s); for the wrong-value class the chosen episode has the error closest to the cohort median error, so the trace is representative rather than extreme; tie-break by (participant, session, start); never chosen for appearance"},
        {"item": "trace_signals", "value": "polar_hr (offset-adjusted phoneTimestamp), galaxy_hr + galaxy_hr_status (hrStatus), ppg (raw counts, status==0 only), acc_magnitude = sqrt(x^2+y^2+z^2)"},
        {"item": "trace_blanks", "value": "galaxy_hr and ppg values are blank when the device status is not usable; the sample is kept so the time axis stays real"},
        {"item": "dev_cohort", "value": "16 participants, 24,924 reference-valid windows, 8 s window / 2 s stride"},
        {"item": "sealed_cohort", "value": "5 evaluable participants (P08 not evaluable: missing GalaxyWatch/HR.csv), 7,713 windows; aggregate values only, no raw SEALED read in this build"},
        {"item": "input_endpoint_windows_sha256", "value": sha256(F_WINDOWS)},
        {"item": "input_oof_sha256", "value": sha256(F_OOF)},
        {"item": "input_v1_7_result_sha256", "value": sha256(F_V17)},
        {"item": "input_v1_3_review_sha256", "value": sha256(F_V13)},
        {"item": "input_v2_online_sha256", "value": sha256(F_V2ON)},
        {"item": "input_v3_verification_sha256", "value": sha256(F_V3VER)},
        {"item": "auroc_ci", "value": f"participant-cluster bootstrap over 16 DEV participants, {N_BOOT} reps, seed {SEED}; point estimates reproduce the frozen values to 1e-12"},
        {"item": "known_limit_F3B", "value": "SEALED per-subject n_reference is not in any frozen artefact, so n_reference is blank for those five rows"},
        {"item": "known_limit_F3C", "value": "DEV has two frozen bootstrap realisations of the same share ([0.1406,0.2790] in the v1.6 verification, [0.1408,0.2797] in the v1.3 review); F3C reports the v1.6 interval and carries the other in ci_alt_record rather than merging them"},
        {"item": "known_limit_F4C", "value": "SEALED condition values (value_A/value_B) were never frozen; only the per-subject delta exists"},
        {"item": "known_limit_F5B_F5C", "value": "DEV only, because SEALED per-subject denominators are not frozen aggregates"},
    ])
    write_sheet(wb, "README", readme, widths={"item": 34, "value": 118}, pct_cols=set())

    write_sheet(wb, "F2A_WrongTrace", f2["F2A_WrongTrace"]["df"],
                widths={"time_s": 11, "signal": 20, "value": 14, "unit": 12, "status_flag": 11},
                pct_cols=set())
    write_sheet(wb, "F2B_MissingTrace", f2["F2B_MissingTrace"]["df"],
                widths={"time_s": 11, "signal": 20, "value": 14, "unit": 12, "status_flag": 11},
                pct_cols=set())
    write_sheet(wb, "F2C_OutageCCDF", f2c,
                widths={"event_class": 14, "duration_s": 12, "n_events_ge_duration": 21,
                        "survival_fraction": 18, "n_events_total": 16})
    write_sheet(wb, "F3A_Composition", f3a)
    write_sheet(wb, "F3B_Subjects", f3b)
    write_sheet(wb, "F3C_Confidence", f3c)
    write_sheet(wb, "F4A_ActivityStates", f4a)
    write_sheet(wb, "F4B_ActivityMissing", f4b)
    write_sheet(wb, "F4C_PairedActivity", f4c)
    write_sheet(wb, "F5A_Population", f5a)
    write_sheet(wb, "F5B_Availability", f5b)
    write_sheet(wb, "F5C_Coverage", f5c)
    write_sheet(wb, "S1A_AUROC", s1a)
    write_sheet(wb, "S1B_AlertCurve", s1b)
    write_sheet(wb, "S1C_SubjectGains", s1c)
    write_sheet(wb, "S2_BudgetAudit", s2)

    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT_XLSX)

    summary = {
        "workbook": str(OUT_XLSX),
        "sha256": sha256(OUT_XLSX),
        "bytes": OUT_XLSX.stat().st_size,
        "sheets": [ws.title for ws in wb.worksheets],
        "checks": CHECKS,
        "all_checks_pass": all(c["pass"] for c in CHECKS),
        "trace_meta": {k: v["meta"] for k, v in f2.items()},
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    OUT_CHECKS.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = main()
    print(json.dumps({k: s[k] for k in ("workbook", "sha256", "bytes", "sheets",
                                        "all_checks_pass")}, indent=1, ensure_ascii=False))
    bad = [c for c in s["checks"] if not c["pass"]]
    print("failing checks:", bad if bad else "none")
    for c in s["checks"]:
        print(f"  {c['id']:4s} {'PASS' if c['pass'] else 'FAIL'}  {c['what']}: got={c['got']} exp={c['expected']}")
