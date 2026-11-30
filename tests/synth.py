"""Synthetic fixtures for the analysis-stage tests.

No authorised recording is read here.  Every table is generated from a fixed RNG
so a failing test always fails the same way, and the shapes follow the frozen
column contracts of `arms`, `online` and `figuredata`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hrguard.arms import (WINDOW_MS, STRIDE_MS, LEAD_MS, HR_STATE_FEATS, ACC_FEATS,
                          PPG_FEATS, M1_COLS, M2_COLS)

FEATS = HR_STATE_FEATS + ACC_FEATS + PPG_FEATS
PARTICIPANTS = ("P01", "P02", "P03", "P04", "P05", "P06")


def window_grid(n_participants: int = 6, n_sessions: int = 2, n_windows: int = 40,
                seed: int = 7):
    """`universe` + `features` tables on the 2 s grid.

    Failure runs are planted in blocks so that episode logic has something real to
    merge: a 4-window unreliable run becomes one 14 s episode, not four events.
    """
    rng = np.random.default_rng(seed)
    uni, feat = [], []
    for pi in range(n_participants):
        pid = PARTICIPANTS[pi % len(PARTICIPANTS)]
        for si in range(n_sessions):
            sess = f"s{si}"
            base = 1_700_000_000_000 + pi * 10_000_000 + si * 1_000_000
            missing = np.zeros(n_windows, dtype=bool)
            wrong = np.zeros(n_windows, dtype=bool)
            for start in (7, 20, 31):
                if start + 4 > n_windows:
                    continue
                if (start + si) % 2 == 0:
                    missing[start:start + 4] = True
                else:
                    wrong[start:start + 4] = True
            for k in range(n_windows):
                st = base + k * STRIDE_MS
                y_missing = int(missing[k])
                y_wrong = int(wrong[k])
                y_unrel = int(y_missing or y_wrong)
                uni.append({"participant": pid, "session": sess, "start_ms": st,
                            "watch_missing": y_missing, "bad10": y_wrong,
                            "watch_ok": int(not y_missing), "y_missing": y_missing,
                            "y_error": y_wrong, "y_unreliable": y_unrel,
                            "error_bpm": float(np.nan if not y_wrong
                                               else 10.0 + rng.integers(1, 12))})
                row = {"participant": pid, "session": sess, "start_ms": st,
                       "watch_missing": y_missing, "bad10": y_wrong,
                       "y_unreliable": y_unrel, "y_missing": y_missing,
                       "y_error": y_wrong,
                       "valid_hr_fraction": float(rng.uniform(0.2, 1.0)),
                       "n_watch_any": int(rng.integers(0, 5)),
                       "n_watch_valid": int(rng.integers(0, 5)),
                       "acc_motion": float(rng.uniform(0, 9.8))}
                for c in HR_STATE_FEATS[1:] + ACC_FEATS[1:] + PPG_FEATS:
                    row[c] = float(rng.normal())
                row["ppg_peak_exists"] = float(rng.integers(0, 2))
                feat.append(row)
    u = pd.DataFrame(uni)
    f = pd.DataFrame(feat)
    # the arm code reads f_ prefixed copies of every feature
    for c in FEATS:
        f[f"f_{c}"] = f[c].astype(float)
    return u, f


def online_tables(seed: int = 11):
    """Score / episode / hour inputs for the three alarm policies."""
    rng = np.random.default_rng(seed)
    rows, events, hours = [], [], {}
    for pi, pid in enumerate(PARTICIPANTS[:4]):
        sess = "s0"
        base = 1_700_000_000_000 + pi * 1_000_000
        n = 120
        hours[pid] = n * STRIDE_MS / 3.6e6
        for k in range(n):
            rows.append({"participant": pid, "session": sess,
                         "t_start": base + k * STRIDE_MS,
                         "h_start": base + k * STRIDE_MS - LEAD_MS,
                         "score": float(rng.normal())})
        for k in (30, 60, 95):
            events.append({"participant": pid, "session": sess, "episode_id": k,
                           "t_start": base + k * STRIDE_MS})
    tab = pd.DataFrame(rows)
    sess = {p: [("s0", int(tab[tab.participant == p].t_start.min()) - WINDOW_MS,
                 int(tab[tab.participant == p].t_start.max()) + WINDOW_MS)]
            for p in hours}
    score = {(r.participant, "s0", int(r.t_start)): float(r.score)
             for r in tab.itertuples()}
    return {"pid_index": tab, "sess": sess, "score": score,
            "events": pd.DataFrame(events), "hours": hours}


def episode_frame():
    """Hand-built episode table with a known mean error per episode."""
    return pd.DataFrame([
        {"participant": "P01", "session": "s0", "start_ms": 0, "end_ms": 16_000,
         "n_windows": 5, "duration_s": 16.0, "mean_error_bpm": 10.0},
        {"participant": "P02", "session": "s0", "start_ms": 0, "end_ms": 16_000,
         "n_windows": 5, "duration_s": 16.0, "mean_error_bpm": 20.0},
        {"participant": "P03", "session": "s0", "start_ms": 0, "end_ms": 16_000,
         "n_windows": 5, "duration_s": 16.0, "mean_error_bpm": 40.0},
    ]), {"P01": [("s0", -60_000, 60_000)],
         "P02": [("s0", -60_000, 60_000)],
         "P03": [("s0", -60_000, 60_000)]}


def online_record(seed: int = 3, arms=None):
    """Minimal `online` JSON as written by stage 14, for the plotting functions."""
    rng = np.random.default_rng(seed)
    arms = arms or ("B1_best_rule", "B2_acc_motion", "M1_hr_acc", "M2_plus_ppg", "R_random")
    policies = {}
    for pol in ("controlled", "uncontrolled", "crossthreshold"):
        policies[pol] = {}
        for a in arms:
            policies[pol][a] = {}
            for b in (5, 10, 20, 40):
                alarms = int(rng.integers(10, 60))
                policies[pol][a][f"budget_{b}"] = {
                    "policy": pol, "alarms": alarms,
                    "alarms_per_hour": float(alarms / 14.0),
                    "budget_target_alarms": int(round(b * 14.0)),
                    "events_detected": int(rng.integers(1, 10)),
                    "episode_recall": float(rng.uniform(0.05, 0.6)),
                    "false_alarms_per_hour": float((alarms - 3) / 14.0),
                    "recall_definition": "x",
                    "monitored_hours": 14.0,
                    "per_participant_recall": {"P01": 0.1, "P02": 0.4, "P03": 0.2, "P04": 0.5},
                }
    return {"policies": policies,
            "controlled": {"folds": [{"fold": 0, "train_subjects": ["P01"],
                                      "test_subjects": ["P02"]}]},
            "data": {"total_participant_hours": 14.0}}
