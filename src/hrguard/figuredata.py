"""Plot data for the manuscript figures, regenerated from frozen artefacts.

WHAT THIS MODULE PRODUCES
-------------------------
One tidy table per figure panel, sitting immediately under the figure: x, y, the
series identifier, the denominator and the counts a reader would otherwise have
to take on trust.  Nothing here draws anything; the plotting layer is separate so
that a figure can be redrawn without touching a number, and a number can be
checked without opening a plotting library.

WHERE THE NUMBERS COME FROM
---------------------------
Three sources, in this order of preference.

  The window universe  (`endpoint_audit_windows.csv`, development cohort only).
      Counts, shares, per-participant values, activity composition and failure
      episodes are all recomputed from it here.

  The committed evidence of the held-out cohort
      (`evidence/V1_7_CONFIRMATION_RESULT.json`).  Its five participants were
      measured once and are not re-read; every confirmation number in these
      tables is a frozen aggregate carried across, never a fresh computation.

  The downstream audits  (stage 13 out-of-fold summary, stage 14 online audit).
      AUROC, its interval, the recall-versus-budget curve and the per-participant
      gains are read from those summaries rather than refitted here.

Raw device files are needed for exactly two panels (Fig.4a and Fig.4b, the two
example traces).  Without a raw root those two panels are skipped with a clear
message; the other sixteen are still produced.

WHAT THIS MODULE REFUSES TO DO
------------------------------
No smoothing, no interpolation, no zero fill, no rounding to match a rendered
image.  A missing value stays missing.  When a panel cannot be produced from a
legitimate source the table says so instead of carrying a plausible number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW_MS = 8000
STRIDE_MS = 2000
LEAD_MS = 10000
EPISODE_MAX_GAP_MS = 2500
ERROR_THRESHOLD_BPM = 10.0
MIN_GOOD_HR = 4

REST_BOOT_SEED = 20261104
REST_BOOT_REPS = 8000

STATE_ORDER = ("correct", "wrong", "insufficient")

# The online panels plot five series.  B0 persistence is constant inside the
# onset population by construction, so it can rank nothing and buy no alarm; it
# stays in the offline ladder (Fig.10a) as the chance line and is left out of the
# alerting panels.
ONLINE_MODELS = ("B1_best_rule", "B2_acc_motion", "M1_hr_acc", "M2_plus_ppg", "R_random")

MODEL_LABEL = {"B0_persistence": "B0 persistence", "B1_best_rule": "B1 best rule",
               "B2_acc_motion": "B2 acc + motion", "M1_hr_acc": "M1 HR + acc",
               "M2_plus_ppg": "M2 + PPG", "R_random": "Random"}
MODEL_ROLE = {"B0_persistence": "baseline (chance reference)",
              "B1_best_rule": "baseline (single rule)",
              "B2_acc_motion": "baseline (single feature)",
              "M1_hr_acc": "model", "M2_plus_ppg": "model",
              "R_random": "reference (random scorer)"}

# ---------------------------------------------------------------- provenance
SRC_DEV = "outputs/evidence/pivot/endpoint_audit_windows.csv (development cohort)"
SRC_SEALED = "evidence/V1_7_CONFIRMATION_RESULT.json (held-out aggregates, committed)"
SRC_AUROC = "outputs/evidence/pivot/crossfit.json (stage 13)"
SRC_ONLINE = "outputs/evidence/pivot/online.json (stage 14)"
SRC_RAW = ("data/raw/<participant>/GalaxyWatch/{HR,PPG,ACC}.csv, "
           "data/raw/<participant>/PolarH10/HR.csv, data/raw/<participant>/Event.csv")


# ---------------------------------------------------------------- cohort counts
def cohort_counts(universe: pd.DataFrame, sealed: dict) -> pd.DataFrame:
    """Wrong versus no-output among unreliable windows, per cohort."""
    rows = []
    dev_w = int(universe[universe.watch_ok == True].bad10.sum())
    dev_r = int(universe.watch_missing.sum())
    dev_n = dev_w + dev_r
    for cohort, n_par, n_fail, n_ref, n_wrong, src in (
            ("DEV", int(universe.participant.nunique()), int(dev_n), dev_r, dev_w, SRC_DEV),
            ("Confirm", int(sealed["cohort"]["n_evaluable"]),
             int(sealed["primary_estimand_E1"]["denominator"]),
             int(sealed["primary_estimand_E1"]["n_refused"]),
             int(sealed["primary_estimand_E1"]["n_wrong"]), SRC_SEALED)):
        for state, k in (("insufficient", n_ref), ("wrong", n_wrong)):
            rows.append({"cohort": cohort, "cohort_n_participants": n_par,
                         "n_unreliable_windows": n_fail, "state": state, "n_windows": k,
                         "share_of_unreliable": k / n_fail,
                         "pct_of_unreliable": 100.0 * k / n_fail, "source_file": src})
    return pd.DataFrame(rows)


def bootstrap_supply_share(universe: pd.DataFrame, n_boot: int = REST_BOOT_REPS,
                           seed: int = REST_BOOT_SEED) -> dict:
    """Participant-cluster bootstrap of the pooled supply share.

    Mirrors the frozen procedure: resample participants with replacement, pool
    their windows, recompute the share.  Windows are never resampled
    individually, which would understate the interval by treating one
    participant's 1,600 windows as 1,600 independent observations.
    """
    parts = sorted(set(universe.participant))
    n = len(parts)
    by = {p: universe[universe.participant == p] for p in parts}

    def share(df):
        w = int(df[df.watch_ok == True].bad10.sum())
        r = int(df.watch_missing.sum())
        return w / (w + r) if (w + r) else float("nan")

    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = [parts[i] for i in rng.integers(0, n, size=n)]
        vals.append(share(pd.concat([by[p] for p in pick], ignore_index=True)))
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    lo, hi = np.quantile(a, [0.025, 0.975])
    return {"point": share(universe), "ci_lower": float(lo), "ci_upper": float(hi),
            "n_participants": n, "n_boot": int(n_boot), "seed": int(seed)}


def confidence(universe: pd.DataFrame, sealed: dict) -> pd.DataFrame:
    """Pooled insufficient share with a 95% participant-cluster interval.

    The plotted quantity is the complement of the frozen wrong-value supply
    share; the interval endpoints are exchanged, not recomputed, because
    1 - x is monotone.
    """
    dev = bootstrap_supply_share(universe)
    sup = sealed["primary_estimand_E1"]
    rows = [{"cohort": "DEV", "n_participants": dev["n_participants"],
             "insufficient_share": 1.0 - dev["point"],
             "ci_lower": 1.0 - dev["ci_upper"], "ci_upper": 1.0 - dev["ci_lower"],
             "frozen_wrong_value_supply_share": dev["point"],
             "ci_method": f"participant-cluster bootstrap, {dev['n_boot']} reps, seed {dev['seed']}",
             "source_file": SRC_DEV},
            {"cohort": "Confirm", "n_participants": int(sealed["cohort"]["n_evaluable"]),
             "insufficient_share": 1.0 - float(sup["point_estimate"]),
             "ci_lower": 1.0 - float(sup["ci95_participant_cluster_bootstrap"][1]),
             "ci_upper": 1.0 - float(sup["ci95_participant_cluster_bootstrap"][0]),
             "frozen_wrong_value_supply_share": float(sup["point_estimate"]),
             "ci_method": "participant-cluster bootstrap, committed interval",
             "source_file": SRC_SEALED}]
    out = pd.DataFrame(rows)
    out.insert(2, "insufficient_pct", 100.0 * out.insufficient_share)
    out.insert(5, "ci_lower_pct", 100.0 * out.ci_lower)
    out.insert(6, "ci_upper_pct", 100.0 * out.ci_upper)
    out.insert(7, "reference_line_pct", 50.0)
    return out


def participants(universe: pd.DataFrame, sealed: dict) -> pd.DataFrame:
    """Per-participant insufficient share among that participant's failures."""
    rows = []
    for p, g in universe.groupby("participant"):
        w = int(g[g.watch_ok == True].bad10.sum())
        r = int(g.watch_missing.sum())
        rows.append({"participant_id": p, "cohort": "DEV",
                     "n_unreliable_windows": w + r, "n_insufficient_windows": r,
                     "n_wrong_windows": w,
                     "insufficient_share_among_failures": r / (w + r) if (w + r) else np.nan,
                     "n_reference_valid_windows": int(g.ref_ok.sum()) if "ref_ok" in g else None,
                     "source_file": SRC_DEV})
    ledger = {c["quantity"]: c["ledger"]
              for c in sealed["independent_recomputation"]["checks"]}
    per = None
    for k, v in ledger.items():
        if isinstance(v, dict) and k.startswith("per_participant"):
            per = v
    if per:
        for pid, (w, r) in sorted(per.items()):
            rows.append({"participant_id": pid, "cohort": "Confirm",
                         "n_unreliable_windows": int(w) + int(r),
                         "n_insufficient_windows": int(r), "n_wrong_windows": int(w),
                         "insufficient_share_among_failures": int(r) / (int(w) + int(r)),
                         "n_reference_valid_windows": None,
                         "source_file": SRC_SEALED})
    out = pd.DataFrame(rows)
    out["insufficient_pct_among_failures"] = 100.0 * out.insufficient_share_among_failures
    return out[["participant_id", "cohort", "n_unreliable_windows", "n_insufficient_windows",
                "n_wrong_windows", "insufficient_share_among_failures",
                "insufficient_pct_among_failures", "n_reference_valid_windows", "source_file"]]


# ---------------------------------------------------------------- failure episodes
def failure_episodes(windows: pd.DataFrame, flag: str) -> pd.DataFrame:
    """Contiguous runs of `flag` inside one participant x session.

    Consecutive window starts no more than 2.5 s apart belong to one event, so
    five overlapping 8 s windows on a 2 s grid are one 16 s episode rather than
    five.  Duration = last start - first start + 8 s.  ``mean_error_bpm`` is the
    mean absolute error over the windows of the episode, i.e. an episode-level
    quantity and not the error of its first window; the two are not
    interchangeable when an episode is used as a figure example.
    """
    out = []
    for (pid, sess), g in windows.groupby(["participant", "session"], sort=False):
        g = g.sort_values("start_ms")
        v = g[flag].to_numpy(dtype=bool)
        st = g.start_ms.to_numpy(dtype=float)
        err = (g["error_bpm"].to_numpy(dtype=float) if "error_bpm" in g.columns
               else np.full(len(g), np.nan))
        i = 0
        while i < len(v):
            if v[i]:
                j = i + 1
                while j < len(v) and v[j] and (st[j] - st[j - 1]) <= EPISODE_MAX_GAP_MS:
                    j += 1
                sub = err[i:j]
                out.append({"participant": pid, "session": sess, "start_ms": float(st[i]),
                            "end_ms": float(st[j - 1] + WINDOW_MS), "n_windows": int(j - i),
                            "duration_s": float((st[j - 1] - st[i] + WINDOW_MS) / 1000.0),
                            "mean_error_bpm": float(np.nanmean(sub)) if np.isfinite(sub).any()
                            else float("nan")})
                i = j
            else:
                i += 1
    return pd.DataFrame(out)


def ccdf(windows: pd.DataFrame) -> pd.DataFrame:
    """Complementary CDF of failure duration, one step curve per failure class."""
    frames = []
    for cls, flag in (("insufficient", "y_missing"), ("wrong", "y_error")):
        d = failure_episodes(windows, flag).duration_s.to_numpy(float)
        grid = np.unique(d)
        frames.append(pd.DataFrame({
            "event_class": cls, "duration_s": grid,
            "n_events_ge_duration": [int((d >= g).sum()) for g in grid],
            "survival_probability": [float((d >= g).mean()) for g in grid],
            "n_events_total": len(d), "source_file": SRC_DEV}))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- participants' trade-off
def availability(universe: pd.DataFrame) -> pd.DataFrame:
    """Availability against conditional accuracy, one row per DEV participant.

    Availability is the share of reference-valid windows where the device said
    anything at all; conditional accuracy is the share of those reported windows
    that were right.  The second number conditions on delivery, which is exactly
    why it flatters the device: the refusals have already been removed.
    """
    rows = []
    for p, g in universe.groupby("participant"):
        n_ref = int(len(g))
        n_rep = int((g.watch_ok == True).sum())
        n_ok = n_rep - int(g[g.watch_ok == True].bad10.sum())
        rows.append({"participant_id": p, "cohort": "DEV",
                     "availability": n_rep / n_ref if n_ref else np.nan,
                     "availability_pct": 100.0 * (n_rep / n_ref) if n_ref else np.nan,
                     "conditional_accuracy": n_ok / n_rep if n_rep else np.nan,
                     "conditional_accuracy_pct": 100.0 * (n_ok / n_rep) if n_rep else np.nan,
                     "n_reference_valid_windows": n_ref, "n_reported_windows": n_rep,
                     "n_correct_windows": n_ok, "source_file": SRC_DEV})
    return pd.DataFrame(rows).sort_values("availability").reset_index(drop=True)


def coverage_gap(universe: pd.DataFrame) -> pd.DataFrame:
    """Conditional accuracy against full correct coverage: the same windows twice.

    Conditional accuracy counts correct windows over REPORTED windows; full
    correct coverage counts them over REFERENCE-VALID windows.  Both are correct
    fractions of different populations, and the gap between them is the size of
    the flattery.
    """
    a = availability(universe)
    out = a[["participant_id", "cohort", "conditional_accuracy", "conditional_accuracy_pct",
             "n_reference_valid_windows", "n_reported_windows", "n_correct_windows",
             "source_file"]].copy()
    out.insert(4, "full_correct_coverage",
               a.n_correct_windows / a.n_reference_valid_windows)
    out.insert(5, "full_correct_coverage_pct", 100.0 * out.full_correct_coverage)
    out.insert(8, "gap_pp", 100.0 * (out.conditional_accuracy - out.full_correct_coverage))
    return out.sort_values("gap_pp", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- activity panels
def activity_states(universe: pd.DataFrame) -> pd.DataFrame:
    """Three-state composition of every activity segment, in long form."""
    rows = []
    for act, g in universe.groupby("session"):
        n = len(g)
        w = int(g[g.watch_ok == True].bad10.sum())
        r = int(g.watch_missing.sum())
        c = n - w - r
        for state, k in (("correct", c), ("wrong", w), ("insufficient", r)):
            rows.append({"activity": act, "n_reference_valid_windows": n,
                         "n_participants": int(g.participant.nunique()),
                         "state": state, "n_windows": int(k),
                         "share_of_reference": k / n if n else np.nan,
                         "pct_of_reference": 100.0 * k / n if n else np.nan,
                         "source_file": SRC_DEV})
    out = pd.DataFrame(rows)
    # The panel orders activities by how often the device is unreliable at all
    # (wrong + insufficient over reference-valid windows), not by how a failure
    # presents itself, so the rank uses the pooled unreliable share.
    pooled = (out[out.state != "correct"].groupby("activity").n_windows.sum()
              / out.groupby("activity").n_reference_valid_windows.first())
    order = pooled.sort_values(ascending=False).index.tolist()
    rank = {a: i + 1 for i, a in enumerate(order)}
    out["activity_rank"] = out.activity.map(rank)
    return (out.sort_values(["activity_rank", "state"]).reset_index(drop=True)
            [["activity", "activity_rank", "n_reference_valid_windows", "n_participants",
              "state", "n_windows", "share_of_reference", "pct_of_reference", "source_file"]])


def activity_failures(universe: pd.DataFrame) -> pd.DataFrame:
    """Insufficient share among FAILED windows, per activity segment.

    The denominator is failures, not reference-valid windows: this panel asks how
    a failure tends to present itself, not how often it happens.
    """
    rows = []
    for act, g in universe.groupby("session"):
        w = int(g[g.watch_ok == True].bad10.sum())
        r = int(g.watch_missing.sum())
        rows.append({"activity": act, "n_insufficient_windows": r, "n_failed_windows": w + r,
                     "insufficient_share_among_failures": r / (w + r) if (w + r) else np.nan,
                     "n_wrong_windows": w, "n_reference_valid_windows": int(len(g)),
                     "n_participants": int(g.participant.nunique()), "source_file": SRC_DEV})
    out = pd.DataFrame(rows)
    out["insufficient_pct_among_failures"] = 100.0 * out.insufficient_share_among_failures
    # Same activity order as the composition panel above: the two panels are read
    # side by side, so a different sort would silently break that correspondence.
    out["_u"] = ((out.n_failed_windows) / out.n_reference_valid_windows)
    out = out.sort_values(["_u", "activity"], ascending=[False, True]).drop(columns="_u")
    return out[["activity", "n_insufficient_windows", "n_failed_windows",
                "insufficient_share_among_failures", "insufficient_pct_among_failures",
                "n_wrong_windows", "n_reference_valid_windows", "n_participants",
                "source_file"]].reset_index(drop=True)


def population(universe: pd.DataFrame, sealed: dict) -> pd.DataFrame:
    """Three-state composition over the common reference-valid denominator."""
    rows = []
    dev_w = int(universe[universe.watch_ok == True].bad10.sum())
    dev_r = int(universe.watch_missing.sum())
    dev_n = len(universe)
    for state, k in (("correct", dev_n - dev_w - dev_r), ("wrong", dev_w),
                     ("insufficient", dev_r)):
        rows.append({"cohort": "DEV", "state": state, "n_windows": k,
                     "share_of_reference_valid": k / dev_n,
                     "pct_of_reference_valid": 100.0 * k / dev_n,
                     "n_reference_valid_windows": dev_n,
                     "cohort_n_participants": int(universe.participant.nunique()),
                     "source_file": SRC_DEV})
    sup = sealed["primary_estimand_E1"]
    n_w, n_r = int(sup["n_wrong"]), int(sup["n_refused"])
    n_all = int(sup["windows_total"])
    for state, k in (("correct", n_all - n_w - n_r), ("wrong", n_w), ("insufficient", n_r)):
        rows.append({"cohort": "Confirm", "state": state, "n_windows": k,
                     "share_of_reference_valid": k / n_all,
                     "pct_of_reference_valid": 100.0 * k / n_all,
                     "n_reference_valid_windows": n_all,
                     "cohort_n_participants": int(sealed["cohort"]["n_evaluable"]),
                     "source_file": SRC_SEALED})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- ranking panels
def auroc_ladder(crossfit: dict) -> pd.DataFrame:
    rows = []
    for arm, v in crossfit["arms"].items():
        rows.append({"model": arm, "model_label": MODEL_LABEL.get(arm, arm),
                     "model_role": MODEL_ROLE.get(arm, ""), "auroc": v["auroc"],
                     "ci_lower": v["auroc_ci_lower"], "ci_upper": v["auroc_ci_upper"],
                     "n_participants": int(crossfit["data"]["participants"]),
                     "n_windows": int(crossfit["data"]["onset_population_rows"]),
                     "ci_method": v["ci_method"], "source_file": SRC_AUROC})
    return pd.DataFrame(rows)


def recall_curve(online: dict) -> pd.DataFrame:
    rows = []
    for arm in ONLINE_MODELS:
        for tag, r in online["policies"]["controlled"][arm].items():
            rows.append({"model": arm, "model_label": MODEL_LABEL.get(arm, arm),
                         "nominal_budget_alarms_per_hour": float(tag.split("_")[1]),
                         "actual_alerts_per_hour": r["alarms_per_hour"],
                         "event_recall": r["episode_recall"],
                         "event_recall_pct": 100.0 * r["episode_recall"],
                         "alarms": r["alarms"], "budget_target_alarms": r["budget_target_alarms"],
                         "events_detected": r["events_detected"],
                         "false_alarms_per_hour": r["false_alarms_per_hour"],
                         "policy": r["policy"], "recall_definition": r["recall_definition"],
                         "weighting": "pooled across participants; alerts per participant-hour",
                         "strategy_control": "controlled (proportional controller active)",
                         "source_file": SRC_ONLINE})
    return (pd.DataFrame(rows)
            .sort_values(["model", "nominal_budget_alarms_per_hour"]).reset_index(drop=True))


def subject_gains(online: dict, budget: float = 20.0) -> pd.DataFrame:
    """Per-participant recall of M1 and M2 against the B2 baseline."""
    pol = online["policies"]["controlled"]
    tag = f"budget_{budget:g}"
    b2 = pol["B2_acc_motion"][tag]["per_participant_recall"]
    m1 = pol["M1_hr_acc"][tag]["per_participant_recall"]
    m2 = pol["M2_plus_ppg"][tag]["per_participant_recall"]
    rows = []
    for p in sorted(b2):
        rows.append({"participant_id": p, "nominal_budget_alarms_per_hour": budget,
                     "recall_B2": b2[p], "recall_M1": m1[p], "recall_M2": m2[p],
                     "M1_minus_B2": m1[p] - b2[p], "M1_minus_B2_pp": 100.0 * (m1[p] - b2[p]),
                     "M2_minus_B2": m2[p] - b2[p], "M2_minus_B2_pp": 100.0 * (m2[p] - b2[p]),
                     "policy": pol["B2_acc_motion"][tag]["policy"],
                     "weighting": "per participant (equal-weight paired values)",
                     "strategy_control": "controlled (proportional controller active)",
                     "source_file": SRC_ONLINE})
    return pd.DataFrame(rows)


def budget_audit(online: dict, policy: str) -> pd.DataFrame:
    """Realised alerts per participant-hour against the nominal budget."""
    rows = []
    for arm in ONLINE_MODELS:
        for tag, r in online["policies"][policy][arm].items():
            nominal = float(tag.split("_")[1])
            rows.append({"model": arm, "model_label": MODEL_LABEL.get(arm, arm),
                         "nominal_budget_alarms_per_hour": nominal,
                         "identity_line_alerts_per_hour": nominal,
                         "budget_target_alarms": r["budget_target_alarms"],
                         "alarms": r["alarms"],
                         "actual_alerts_per_hour": r["alarms_per_hour"],
                         "deviation_from_identity_pct": 100.0 * (r["alarms_per_hour"] / nominal - 1.0),
                         "budget_fulfillment": r["alarms"] / r["budget_target_alarms"],
                         "budget_fulfillment_pct": 100.0 * (r["alarms"] / r["budget_target_alarms"]),
                         "event_recall": r["episode_recall"],
                         "event_recall_pct": 100.0 * r["episode_recall"],
                         "policy": r["policy"], "recall_definition": r["recall_definition"],
                         "lead_rule": r.get("lead_rule"),
                         "weighting": "pooled across participants; alerts per participant-hour",
                         "strategy_control": ("controlled (proportional controller active)"
                                              if r.get("controller") else "uncontrolled"),
                         "source_file": SRC_ONLINE})
    return (pd.DataFrame(rows)
            .sort_values(["model", "nominal_budget_alarms_per_hour"]).reset_index(drop=True))


# ---------------------------------------------------------------- example traces
TRACE_PRE_MS = 8000
TRACE_POST_MS = 6000
SIGNAL_ORDER = ("watch_hr", "watch_hr_status", "reference_hr", "ppg_raw", "acc_magnitude")


def sessions_from_events(events: pd.DataFrame) -> list[tuple[str, int, int]]:
    """Session intervals from the ENTER/EXIT stream, pairs taken in arrival order."""
    d = events.copy()
    d["timestamp"] = pd.to_numeric(d["timestamp"], errors="coerce")
    d = d.dropna(subset=["timestamp"]).sort_values("timestamp")
    rows = []
    for _, g in d.groupby("session", sort=False):
        entering = []
        for v in g.itertuples():
            kind = str(v.status).upper()
            if kind == "ENTER":
                entering.append(int(v.timestamp))
            elif kind == "EXIT" and entering:
                start = entering.pop(0)
                end = int(v.timestamp)
                if end - start >= WINDOW_MS:
                    rows.append((str(v.session), start, end))
    return sorted(rows, key=lambda x: x[1])


def _read_stream(path, cols):
    return pd.read_csv(path, usecols=cols, low_memory=False)


def _tidy(df, timecol, cols):
    out = df.copy()
    for c in (timecol, *cols):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return (out.dropna(subset=[timecol]).sort_values(timecol, kind="mergesort")
            .drop_duplicates(subset=[timecol], keep="last").reset_index(drop=True))


def build_trace(raw_root, sid: str, offset_ms: float, t0: float, t1: float,
                origin: float) -> pd.DataFrame:
    """Long-format multi-track trace of raw samples; nothing interpolated.

    `time_s` is measured from `origin`, the first sample of the failing target
    window.  A sample whose device status is not usable keeps its timestamp and
    carries an empty value, so a gap in the figure is a gap in the recording.
    """
    from pathlib import Path
    base = Path(raw_root) / sid
    ppg = _tidy(_read_stream(base / "GalaxyWatch" / "PPG.csv", ["timestamp", "ppg", "status"]),
                "timestamp", ["ppg", "status"])
    acc = _tidy(_read_stream(base / "GalaxyWatch" / "ACC.csv", ["timestamp", "x", "y", "z"]),
                "timestamp", ["x", "y", "z"])
    whr = _tidy(_read_stream(base / "GalaxyWatch" / "HR.csv", ["timestamp", "hr", "hrStatus"]),
                "timestamp", ["hr", "hrStatus"])
    pol = _read_stream(base / "PolarH10" / "HR.csv", ["phoneTimestamp", "hr"]) \
        .rename(columns={"phoneTimestamp": "timestamp"})
    pol = _tidy(pol, "timestamp", ["hr"])
    pol["timestamp"] = pol["timestamp"] + float(offset_ms)

    def window(df):
        return df[(df.timestamp >= t0) & (df.timestamp <= t1)]

    rows = []
    p = window(pol)
    valid = np.isfinite(p.hr.to_numpy(float)) & p.hr.between(40, 200).to_numpy()
    for (ts, hr), ok in zip(p[["timestamp", "hr"]].to_numpy(), valid):
        rows.append({"time_s": (ts - origin) / 1000.0, "series": "reference_hr",
                     "value": float(hr) if ok else None, "unit": "bpm", "device_status_code": None})

    h = window(whr)[["timestamp", "hr", "hrStatus"]].to_numpy()
    for ts, hr, st in h:
        ok = (st == 1) and np.isfinite(hr) and 40 <= hr <= 200
        rows.append({"time_s": (ts - origin) / 1000.0, "series": "watch_hr",
                     "value": float(hr) if ok else None, "unit": "bpm", "device_status_code": int(st)})
        rows.append({"time_s": (ts - origin) / 1000.0, "series": "watch_hr_status",
                     "value": int(st), "unit": "code", "device_status_code": int(st)})

    for ts, v, st in window(ppg)[["timestamp", "ppg", "status"]].to_numpy():
        ok = (st == 0) and np.isfinite(v)
        rows.append({"time_s": (ts - origin) / 1000.0, "series": "ppg_raw",
                     "value": float(v) if ok else None, "unit": "adc_counts",
                     "device_status_code": int(st)})

    a = window(acc)
    mag = np.sqrt((a[["x", "y", "z"]].to_numpy(float) ** 2).sum(axis=1))
    for ts, m in zip(a.timestamp.to_numpy(float), mag):
        rows.append({"time_s": (ts - origin) / 1000.0, "series": "acc_magnitude",
                     "value": float(m) if np.isfinite(m) else None, "unit": "m/s^2",
                     "device_status_code": None})

    out = pd.DataFrame(rows)
    out["time_s"] = out["time_s"].round(3)
    order = {s: i for i, s in enumerate(SIGNAL_ORDER)}
    out["_o"] = out.series.map(order)
    return out.sort_values(["time_s", "_o"]).drop(columns="_o").reset_index(drop=True)


def pick_episode(episodes: pd.DataFrame, sess_map: dict, target_s: float,
                 cohort_median_error: float | None = None):
    """Deterministic choice of one representative episode of a given duration.

    Among episodes of the class-median duration that have enough session context
    on both sides, the refusal class takes the earliest and the wrong-value class
    takes the one whose episode-mean error is closest to the cohort median error.
    The choice is therefore representative rather than extreme, and it is
    reproducible without hand selection.  The context requirement is relaxed only
    if nothing satisfies it; the tie-break is always (participant, start_ms).
    """
    cand = episodes[episodes.duration_s == target_s]
    keep = []
    for r in cand.itertuples():
        hits = [(s, e) for (n, s, e) in sess_map.get(r.participant, [])
                if n == r.session and s <= r.start_ms < e]
        if not hits:
            continue
        s0, s1 = hits[0]
        ctx_ok = ((r.start_ms - s0) >= TRACE_PRE_MS and (s1 - r.end_ms) >= TRACE_POST_MS)
        keep.append((r.participant, r.session, r.start_ms, s0, s1,
                     getattr(r, "mean_error_bpm", np.nan), ctx_ok))
    if not keep:
        raise RuntimeError(f"no episode of duration {target_s:g} s with session context")

    def key(x):
        dist = (abs(x[5] - cohort_median_error)
                if (cohort_median_error is not None
                    and np.isfinite(cohort_median_error) and np.isfinite(x[5]))
                else 0.0)
        return (not x[6], dist, x[0], x[2])

    keep.sort(key=key)
    return keep[0][:5]


def trace_panel(raw_root, universe: pd.DataFrame, offsets: dict, event_class: str) -> pd.DataFrame:
    """One example trace for a failure class, with the participant id attached."""
    flag = "y_error" if event_class == "wrong" else "y_missing"
    eps = failure_episodes(universe, flag)
    if "error_bpm" in universe.columns and flag == "y_error":
        ref_err = float(universe.loc[universe[flag] == 1, "error_bpm"].median())
    else:
        ref_err = None
    med = float(eps.duration_s.median())
    sess_map = {}
    for sid in sorted(universe.participant.unique()):
        sess_map[sid] = sessions_from_events(
            pd.read_csv(f"{raw_root}/{sid}/Event.csv"))
    pid, session, start, s0, s1 = pick_episode(eps, sess_map, med, ref_err)
    row = eps[(eps.participant == pid) & (eps.session == session) & (eps.start_ms == start)].iloc[0]
    t0 = max(float(s0), float(start) - TRACE_PRE_MS)
    t1 = min(float(s1), float(row.end_ms) + TRACE_POST_MS)
    tr = build_trace(raw_root, pid, offsets[pid], t0, t1, float(start))
    tr.insert(0, "session_id", session)
    tr.insert(0, "participant_id", pid)
    return tr


# ---------------------------------------------------------------- assembly
FIGURE_PLAN = (
    ("01_Fig1", "Fig.1", "Study design and reliability-evaluation framework", None,
     "schematic; no plotted series"),
    ("02_Fig2a", "Fig.2a", "One erroneous-output episode, four signal tracks", "trace_wrong",
     "raw samples, no interpolation"),
    ("03_Fig2b", "Fig.2b", "One no-output episode, gaps preserved", "trace_refused",
     "raw samples, no interpolation"),
    ("04_Fig2c", "Fig.2c", "Failure-duration CCDF for both failure classes", "ccdf",
     "complete step curve"),
    ("05_Fig3a", "Fig.3a", "Composition of unreliable windows, DEV and Confirm", "counts", None),
    ("06_Fig3b", "Fig.3b", "No-output share among failures with 95% CI", "confidence",
     "plotted value is the complement of the frozen supply share"),
    ("07_Fig3c", "Fig.3c", "Per-participant no-output share", "participants",
     "Confirm windows-valid denominators are not frozen and stay blank"),
    ("08_Fig4a", "Fig.4a", "Three output states by activity, ordered by unreliable share",
     "activity_states", "long form"),
    ("09_Fig4b", "Fig.4b", "No-output share among failures by activity", "activity_failures",
     "denominator is failed windows"),
    ("10_Fig5a", "Fig.5a", "Three-state composition over one common denominator",
     "population", "both cohorts"),
    ("11_Fig5b", "Fig.5b", "Availability against conditional accuracy", "availability",
     "DEV only"),
    ("12_Fig5c", "Fig.5c", "Conditional accuracy against full correct coverage",
     "coverage", "DEV only"),
    ("13_Fig6a", "Fig.6a", "Offline AUROC for the six arms", "auroc", "stage 13 summary"),
    ("14_Fig6b", "Fig.6b", "Onset-episode recall against nominal alarm budget",
     "recall", "controlled policy"),
    ("15_FigS1", "Fig.S1", "Per-participant recall gain over B2", "gains",
     "budget 20 per hour"),
    ("16_FigS2a", "Fig.S2a", "Budget audit, controlled policy", "budget_controlled", None),
    ("17_FigS2b", "Fig.S2b", "Budget audit, uncontrolled policy", "budget_uncontrolled",
     "zero lead included"),
    ("18_FigS2c", "Fig.S2c", "Budget audit, cross-threshold policy", "budget_cross",
     "cutoff from training folds"),
)

# The 18-panel export made during the paper audit used an older working
# numbering.  The workbook now follows the published figure numbers, but the
# old sheet names are kept here so the frozen export can still be compared
# panel by panel; they are provenance, not an alternative interface.
LEGACY_FIGURE_SHEETS = {
    "01_Fig1": "01_Fig1", "02_Fig2a": "05_Fig4a", "03_Fig2b": "06_Fig4b",
    "04_Fig2c": "07_Fig5", "05_Fig3a": "02_Fig2a", "06_Fig3b": "03_Fig2b",
    "07_Fig3c": "04_Fig3", "08_Fig4a": "10_Fig8a", "09_Fig4b": "11_Fig8b",
    "10_Fig5a": "12_Fig9", "11_Fig5b": "08_Fig6", "12_Fig5c": "09_Fig7",
    "13_Fig6a": "13_Fig10a", "14_Fig6b": "14_Fig10b", "15_FigS1": "15_FigS1",
    "16_FigS2a": "16_FigS2", "17_FigS2b": "17_FigS3",
    "18_FigS2c": "18_FigS4",
}


def build(universe: pd.DataFrame, sealed: dict, crossfit: dict | None = None,
          online: dict | None = None, raw_root=None, offsets: dict | None = None) -> dict:
    """Build every panel that the available inputs support.

    Returns `{sheet_name: DataFrame}` plus a `_status` mapping used for the index.
    A panel whose inputs are absent is left out and marked, never filled with a
    placeholder number.
    """
    sheets: dict[str, pd.DataFrame] = {}
    status: dict[str, str] = {}
    builders = {
        "counts": lambda: cohort_counts(universe, sealed),
        "confidence": lambda: confidence(universe, sealed),
        "participants": lambda: participants(universe, sealed),
        "ccdf": lambda: ccdf(universe),
        "availability": lambda: availability(universe),
        "coverage": lambda: coverage_gap(universe),
        "activity_states": lambda: activity_states(universe),
        "activity_failures": lambda: activity_failures(universe),
        "population": lambda: population(universe, sealed),
    }
    if crossfit is not None:
        builders["auroc"] = lambda: auroc_ladder(crossfit)
    if online is not None:
        builders["recall"] = lambda: recall_curve(online)
        builders["gains"] = lambda: subject_gains(online)
        builders["budget_controlled"] = lambda: budget_audit(online, "controlled")
        builders["budget_uncontrolled"] = lambda: budget_audit(online, "uncontrolled")
        builders["budget_cross"] = lambda: budget_audit(online, "crossthreshold")
    if raw_root and offsets:
        builders["trace_wrong"] = lambda: trace_panel(raw_root, universe, offsets, "wrong")
        builders["trace_refused"] = lambda: trace_panel(raw_root, universe, offsets, "refused")

    for name, _panel, _desc, key, _note in FIGURE_PLAN:
        if key is None:
            sheets[name] = pd.DataFrame([{"figure_panel": _panel, "figure_content": _desc,
                                          "data_status": "NOT_APPLICABLE",
                                          "note": "schematic figure; no data series"}])
            status[name] = "NOT_APPLICABLE"
            continue
        if key not in builders:
            status[name] = "NOT_PRODUCED_MISSING_INPUT"
            continue
        sheets[name] = builders[key]()
        status[name] = "PASS"
    sheets["_status"] = status
    return sheets


def index_table(status: dict, sheets: dict | None = None) -> pd.DataFrame:
    """One row per panel, in manuscript order, with its own provenance.

    `source_file` is read back off the panel it describes, so a reader can check a
    number against its evidence without opening the code; `n_data_rows` is the
    real row count, including the single-row schematic record.
    """
    rows = []
    for order, (name, panel, desc, _key, note) in enumerate(FIGURE_PLAN, start=1):
        src, n = "", None
        df = (sheets or {}).get(name)
        if df is not None:
            n = int(len(df))
            if "source_file" in df.columns:
                vals = [str(v) for v in pd.unique(df["source_file"]) if isinstance(v, str)]
                src = "; ".join(vals)
        rows.append({"figure_order": order, "sheet_name": name, "figure_panel": panel,
                     "legacy_sheet_name": LEGACY_FIGURE_SHEETS[name],
                     "n_data_rows": n, "figure_content_in_manuscript": desc,
                     "source_file": src,
                     "verification_status": status.get(name, "NOT_PRODUCED_MISSING_INPUT"),
                     "note": note or ""})
    return pd.DataFrame(rows)


def write_workbook(path, sheets: dict) -> None:
    """Write the plot-data workbook: an index sheet, then one sheet per panel."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    head_fill = PatternFill("solid", fgColor="1F3864")
    head_font = Font(bold=True, color="FFFFFF", size=10)
    thin = Side(style="thin", color="BFBFBF")

    idx = index_table(sheets["_status"], sheets)

    wb = Workbook()
    wb.remove(wb.active)

    def add(name, df):
        ws = wb.create_sheet(name)
        cols = list(df.columns)
        for j, c in enumerate(cols, start=1):
            cell = ws.cell(row=1, column=j, value=str(c))
            cell.fill = head_fill
            cell.font = head_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = Border(bottom=thin)
        for i, rec in enumerate(df.itertuples(index=False), start=2):
            for j, v in enumerate(rec, start=1):
                if isinstance(v, (float, np.floating)) and not np.isfinite(float(v)):
                    v = None
                if isinstance(v, np.integer):
                    v = int(v)
                cell = ws.cell(row=i, column=j, value=v)
                cell.font = Font(size=10)
                col = cols[j - 1].lower()
                if isinstance(v, float):
                    if col.endswith("_pct") or col.endswith("_pp") or "per_hour" in col:
                        cell.number_format = "0.0"
                    elif col.endswith("_share") or col in ("auroc", "ci_lower", "ci_upper"):
                        cell.number_format = "0.0000"
                    else:
                        cell.number_format = "0.000"
        ws.freeze_panes = "A2"
        ws.row_dimensions[1].height = 34
        for j, c in enumerate(cols, start=1):
            ws.column_dimensions[get_column_letter(j)].width = max(12, min(24, len(str(c)) + 2))
        if len(df):
            ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{len(df) + 1}"

    add("00_INDEX", idx)
    for name, *_ in [(n,) for n, *_ in FIGURE_PLAN]:
        if name in sheets:
            add(name, sheets[name])
    wb.save(path)
