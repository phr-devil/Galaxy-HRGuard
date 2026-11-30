"""The five-arm offline ranking protocol of the manuscript (development cohort only).

WHAT THIS MODULE IS
-------------------
The manuscript's Figure 10a and Figure 10b do not come from the measurement
pipeline in `measure`.  They come from a separate, pre-registered ranking pilot:
given that the watch is working now, does the legal 8 s window predict that its
output will be unusable ten seconds from now, and does that ranking buy any
usable alarm at a fixed alarm budget?  This module is the instrument for that
pilot.  It fits nothing until `cross_fit` is called, and it reads no held-out
file.

GEOMETRY (frozen, TASKSPEC_V2 / PILOT_V3_EXECUTION_SPEC)
--------------------------------------------------------
    history  H = [s, s + 8000)        predictors come from H only
    target   T = [s + 10000, s + 18000)   2 s lead, no overlap with H
    Y(T)     = 1 if the watch reports < 4 valid HR samples in T,
                 or |median watch HR - mean reference HR| > 10 bpm

A "pair" is one such (H, T) couple on the 2 s window grid.  The modelling
population is the pairs whose HISTORY window is reliable; that is the regime the
scientific question asks about.

THE FIVE ARMS (plus one reference)
----------------------------------
    B0_persistence  the current state, carried forward.  Constant on the
                    history-reliable population by construction, so inside that
                    population it is the chance line, not a model.
    B1_best_rule    the best of four one-feature rules, chosen on the TRAINING
                    rows of each fold only (valid_hr_fraction, watch HR age,
                    vendor HR dispersion, vendor HR step).
    B2_acc_motion   the ACC motion summary, one feature, not fitted.
    M1_hr_acc       logistic regression on watch-HR state + ACC.
    M2_plus_ppg     the same learner plus the five PPG features.
    R_random        a fixed-seed random permutation: the recall a budget buys
                    with no information at all.

Every fitted arm is a single fixed learner: median imputation, standardisation
and L2 logistic regression with C = 1 and balanced class weights, all three
fitted on the training rows of the fold.  There is no hyper-parameter search,
here or anywhere else in this project.

THE FOLD DEFECT THIS CODE CORRECTS
----------------------------------
The v0.6 pilot kept only GroupKFold's test index and then fitted on that index
and scored its complement, so every model trained on 3-4 participants and each
of the other 13 carried a score from a model that had never seen them but had
also barely seen anyone.  The direction is inverted here: fit on the complement
of the held-out fold, score the held-out fold.  The fold MAP is unchanged, which
is why the two runs are comparable at all.

WHAT IS NOT HERE
----------------
No held-out participant, no raw signal access, no feature re-extraction, no
threshold search.  `cross_fit` refuses a feature table that contains a
held-out participant.  The out-of-fold score table it writes is participant
level and must not be published; only the aggregate summaries are.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline as _sk_pipeline
from sklearn.preprocessing import StandardScaler

from .core import DEV, SEAL

WINDOW_MS = 8000
STRIDE_MS = 2000
LEAD_MS = 10000
COOLDOWN_MS = 10000
ALARM_HORIZON_MS = 10000
MIN_GOOD_HR = 4
ERROR_THRESHOLD_BPM = 10.0

PILOT_SEED = 20261103
BUDGETS_PER_HOUR = (5.0, 10.0, 20.0, 40.0)
RETENTIONS = (0.8, 0.6)

HR_STATE_FEATS = ("valid_hr_fraction", "watch_hr_last_age_ms", "vendor_hr_std",
                  "vendor_hr_delta")
ACC_FEATS = ("acc_motion",)
PPG_FEATS = ("ppg_concentration", "ppg_entropy", "ppg_peak_exists",
             "ppg_hr_disagree", "acc_ppg_overlap")

M1_COLS = tuple(f"f_{c}" for c in HR_STATE_FEATS + ACC_FEATS)
M2_COLS = tuple(f"f_{c}" for c in HR_STATE_FEATS + ACC_FEATS + PPG_FEATS)

LOCOMOTOR_SESSIONS = frozenset({"running", "jogging", "walking"})

ARMS = ("B0_persistence", "B1_best_rule", "B2_acc_motion", "M1_hr_acc",
        "M2_plus_ppg", "R_random")
FITTED_ARMS = ("M1_hr_acc", "M2_plus_ppg")
RULE_NAMES = ("B1_rule_validfrac", "B1_rule_age", "B1_rule_std", "B1_rule_delta",
              "B1_rule_rankavg")

LEARNER = {
    "model": "LogisticRegression",
    "C": 1.0,
    "class_weight": "balanced",
    "max_iter": 2000,
    "random_state": PILOT_SEED,
    "pipeline": "SimpleImputer(median) -> StandardScaler -> LogisticRegression",
    "preprocessing_fitted_on": "training rows of the fold only",
}


# ------------------------------------------------------------------ pair geometry
def build_pairs(features: pd.DataFrame) -> pd.DataFrame:
    """One row per (H, T) couple on the 2 s grid, with H-only predictors attached."""
    df = features.sort_values(["participant", "session", "start_ms"]).reset_index(drop=True)
    idx = {(r.participant, r.session, int(r.start_ms)): i for i, r in enumerate(df.itertuples())}
    rows = []
    for r in df.itertuples():
        j = idx.get((r.participant, r.session, int(r.start_ms) + LEAD_MS))
        if j is None:
            continue
        t = df.iloc[j]
        row = {"participant": r.participant, "session": r.session,
               "h_start": int(r.start_ms), "t_start": int(t.start_ms),
               "h_unreliable": bool(r.watch_missing or r.bad10),
               "h_valid_fraction": float(r.valid_hr_fraction),
               "h_n_watch_any": int(r.n_watch_any), "h_n_watch_valid": int(r.n_watch_valid),
               "t_unreliable": bool(t.y_unreliable > 0.5),
               "t_missing": bool(t.y_missing > 0.5),
               "t_error": bool(t.y_error > 0.5)}
        for c in HR_STATE_FEATS + ACC_FEATS + PPG_FEATS:
            row[f"f_{c}"] = float(getattr(r, c))
        rows.append(row)
    return pd.DataFrame(rows)


def pair_episode_ids(universe: pd.DataFrame) -> pd.DataFrame:
    """Contiguous runs of unreliable windows in TARGET time, over the whole grid.

    Computed on the window grid rather than on the pair table so that a failure
    which began before any predictor existed is not re-labelled as a fresh onset.
    """
    u = universe.sort_values(["participant", "session", "start_ms"]).reset_index(drop=True)
    unrel = (u.y_unreliable > 0.5).to_numpy()
    eid = np.full(len(u), -1, dtype=int)
    cur, n, prev_st = None, 0, None
    for i in range(len(u)):
        pid, sess, st = u.participant.iat[i], u.session.iat[i], int(u.start_ms.iat[i])
        if unrel[i]:
            if cur is None or (pid, sess) != cur or (st - prev_st) > STRIDE_MS + 500:
                cur, cur_id = (pid, sess), n
                n += 1
            eid[i] = cur_id
        else:
            cur = None
        prev_st = st
    return pd.DataFrame({"participant": u.participant, "session": u.session,
                         "start_ms": u.start_ms, "episode_id": eid})


def assign_pair_episodes(pairs: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    ep = pair_episode_ids(universe)
    ep = ep[ep.episode_id >= 0]
    m = pairs.merge(ep, left_on=["participant", "session", "t_start"],
                    right_on=["participant", "session", "start_ms"], how="left")
    out = pairs.copy()
    out["episode_id"] = m["episode_id"].fillna(-1).astype(int).to_numpy()
    return out


def onset_episodes(pairs: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Unreliable episodes whose FIRST target window had a reliable history window.

    Episodes that begin within the first 10 s of a session have no history window
    at all: the failure was already running before anything could be observed, so
    they are not onsets and are excluded from the recall denominator.
    """
    ep = pair_episode_ids(universe)
    first = (ep[ep.episode_id >= 0]
             .groupby(["participant", "session", "episode_id"])
             .start_ms.min().rename("t_start").reset_index())
    j = first.merge(pairs[["participant", "session", "t_start", "h_unreliable"]],
                    on=["participant", "session", "t_start"], how="left")
    j = j[j.h_unreliable.notna()]
    j = j[~j.h_unreliable.astype(bool)]
    n_win = (pairs[pairs.episode_id >= 0]
             .groupby(["participant", "session", "episode_id"])
             .size().rename("n_windows").reset_index())
    j = j.merge(n_win, on=["participant", "session", "episode_id"], how="left")
    return (j[["participant", "session", "episode_id", "t_start", "n_windows"]]
            .sort_values(["participant", "session", "t_start"]).reset_index(drop=True))


def participant_hours(universe: pd.DataFrame, exclude_sessions=()) -> dict:
    """Monitored hours per participant, from the window grid, not from a clock."""
    u = universe if not exclude_sessions else universe[~universe.session.isin(exclude_sessions)]
    out: dict[str, float] = {}
    for (pid, _sess), g in u.groupby(["participant", "session"]):
        out[pid] = out.get(pid, 0.0) + (int(g.start_ms.max() - g.start_ms.min()) + WINDOW_MS) / 3.6e6
    return out


# ------------------------------------------------------------------ arm scores
def _rank01(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(len(x), dtype=float)
    return r / max(len(x) - 1, 1)


def sanitize(s) -> np.ndarray:
    """Map non-finite scores to the column minimum; NaN means 'no signal', not 'best'.

    Deterministic in the whole column, so calling it once at export time or once
    per fold gives the same ordering.
    """
    s = np.asarray(s, dtype=float)
    if np.isfinite(s).all():
        return s
    fill = np.nanmin(s) if np.isfinite(s).any() else 0.0
    return np.where(np.isfinite(s), s, fill)


def rule_scores(pairs: pd.DataFrame) -> dict:
    """The four single-feature rules of arm B1, plus their rank average."""
    v = pairs.f_valid_hr_fraction.to_numpy(dtype=float)
    age = pairs.f_watch_hr_last_age_ms.to_numpy(dtype=float)
    age = np.where(np.isfinite(age), age, float(WINDOW_MS))
    std = np.where(np.isfinite(pairs.f_vendor_hr_std.to_numpy(dtype=float)),
                   pairs.f_vendor_hr_std.to_numpy(dtype=float), 0.0)
    dlt = np.where(np.isfinite(pairs.f_vendor_hr_delta.to_numpy(dtype=float)),
                   pairs.f_vendor_hr_delta.to_numpy(dtype=float), 0.0)
    return {"B1_rule_validfrac": 1.0 - v, "B1_rule_age": age, "B1_rule_std": std,
            "B1_rule_delta": dlt,
            "B1_rule_rankavg": np.mean([_rank01(1.0 - v), _rank01(age),
                                        _rank01(std), _rank01(dlt)], axis=0)}


def make_pipeline():
    """The one frozen learner. Never tuned, never replaced per arm."""
    return _sk_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                        LogisticRegression(C=1.0, class_weight="balanced",
                                           max_iter=2000, random_state=PILOT_SEED))


# ------------------------------------------------------------------ cross-fitting
def _check_dev_only(features: pd.DataFrame) -> None:
    present = set(features.participant.unique().astype(str))
    unknown = present - set(DEV)
    if unknown:
        raise PermissionError(f"participant outside the development cohort: {sorted(unknown)}")
    if present & set(SEAL):
        raise PermissionError("held-out participant present in the feature table")


def cross_fit(features: pd.DataFrame, universe: pd.DataFrame, n_splits: int = 5,
              seed: int = PILOT_SEED) -> dict:
    """Fit the five arms with participant-grouped folds and return the OOF table.

    Returns a dict with `oof` (one row per history-reliable pair, all arm scores,
    the fold and the episode id), `folds` (per-fold composition), `b1_rules`
    (which rule each fold chose and why), `coefficients` (per fold, per fitted
    arm) and `data` (population sizes and monitored hours).
    """
    _check_dev_only(features)
    pairs = assign_pair_episodes(build_pairs(features), universe)
    events = onset_episodes(pairs, universe)
    hours = participant_hours(universe)

    onset = pairs[~pairs.h_unreliable].reset_index(drop=True)
    pid = onset.participant.to_numpy()
    y = onset.t_unreliable.to_numpy(dtype=int)
    if len(np.unique(y)) < 2:
        raise ValueError("the onset population has a single class; nothing to rank")

    folds = np.full(len(onset), -1, dtype=int)
    splitter = GroupKFold(n_splits=n_splits)
    for fi, (_, iva) in enumerate(splitter.split(np.zeros((len(onset), 1)), y, groups=pid)):
        folds[iva] = fi
    if (folds < 0).any():
        raise RuntimeError("fold assignment left rows unassigned")
    onset["fold"] = folds

    # invariants of the corrected direction
    fold_report = []
    for fi in range(n_splits):
        tr, va = np.flatnonzero(folds != fi), np.flatnonzero(folds == fi)
        tr_p, va_p = sorted(set(pid[tr])), sorted(set(pid[va]))
        if set(tr_p) & set(va_p):
            raise RuntimeError(f"fold {fi}: a participant is on both sides of the split")
        fold_report.append({"fold": fi, "train_subjects": tr_p, "test_subjects": va_p,
                            "n_train": int(len(tr)), "n_train_pos": int(y[tr].sum()),
                            "n_test": int(len(va)), "n_test_pos": int(y[va].sum()),
                            "n_train_subjects": len(tr_p), "n_test_subjects": len(va_p)})
    if any(f["n_test_subjects"] > 4 for f in fold_report):
        raise RuntimeError("a fold scores more than four participants; split is not grouped")
    seen = np.zeros(len(onset), dtype=int)
    for fi in range(n_splits):
        seen[folds == fi] += 1
    if not (seen == 1).all():
        raise RuntimeError("a row received more than one out-of-fold score")

    cand = rule_scores(onset)
    cand_names = sorted(cand)
    scores = {n: np.full(len(onset), np.nan) for n in ARMS}
    scores["B0_persistence"] = np.zeros(len(onset))
    scores["B2_acc_motion"] = onset.f_acc_motion.to_numpy(dtype=float)
    scores["R_random"] = np.random.default_rng(seed).permutation(len(onset)).astype(float)

    b1_rules, coefs, pipes = {}, {}, {}
    for fi in range(n_splits):
        tr, va = np.flatnonzero(folds != fi), np.flatnonzero(folds == fi)
        yy = y[tr]
        best, best_name = -1.0, None
        for name in cand_names:
            ap = _average_precision(yy, sanitize(cand[name][tr]))
            if ap > best:
                best, best_name = ap, name
        b1_rules[f"fold_{fi}"] = {"rule": best_name, "train_auprc": round(float(best), 6),
                                  "train_subjects": fold_report[fi]["train_subjects"],
                                  "n_train": int(len(tr)), "n_train_pos": int(yy.sum()),
                                  "selected_on": "TRAIN rows of this fold only"}
        scores["B1_best_rule"][va] = sanitize(cand[best_name][va])
        for tag, cols in (("M1_hr_acc", M1_COLS), ("M2_plus_ppg", M2_COLS)):
            est = clone(make_pipeline()).fit(onset.iloc[tr][list(cols)], yy)
            pipes[(tag, fi)] = est
            scores[tag][va] = est.predict_proba(onset.iloc[va][list(cols)])[:, 1]
            coefs.setdefault(tag, {})[f"fold_{fi}"] = {
                "features": list(cols),
                "coefficients": {c: round(float(v), 6)
                                 for c, v in zip(cols, est[-1].coef_[0])},
                "intercept": round(float(est[-1].intercept_[0]), 6),
                "n_train": int(len(tr)), "n_train_pos": int(yy.sum()),
                "train_subjects": fold_report[fi]["train_subjects"]}

    for n in ARMS:
        if not np.isfinite(sanitize(scores[n])).all():
            raise RuntimeError(f"arm {n} has unassigned or non-finite scores")

    oof = onset[["participant", "session", "h_start", "t_start", "fold", "h_unreliable",
                 "t_unreliable", "t_missing", "t_error", "episode_id"]].copy()
    for n in ARMS:
        oof[f"score_{n}"] = sanitize(scores[n])

    return {"oof": oof, "folds": fold_report, "b1_rules": b1_rules,
            "coefficients": coefs, "events": events, "hours": hours,
            "data": {"universe_windows": int(len(universe)),
                     "pairs_all": int(len(pairs)),
                     "onset_population_rows": int(len(onset)),
                     "onset_positive_windows": int(y.sum()),
                     "onset_episodes": int(len(events)),
                     "participants": int(onset.participant.nunique()),
                     "cells": int(onset.groupby(["participant", "session"]).ngroups),
                     "total_participant_hours": round(float(sum(hours.values())), 4),
                     "participant_hours": {k: round(v, 4) for k, v in sorted(hours.items())}}}


def _average_precision(y, s) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(np.asarray(y, dtype=int), np.asarray(s, dtype=float)))


def onset_events_from_universe(universe: pd.DataFrame) -> pd.DataFrame:
    """Onset episodes derived from the window grid alone.

    Same definition as `onset_episodes`, without needing the pair table: the first
    window of an unreliable run counts as an onset when the grid holds a reliable
    window exactly one lead earlier.  Used by the deployment audit, which receives
    an out-of-fold table rather than the feature table.
    """
    ep = pair_episode_ids(universe)
    first = (ep[ep.episode_id >= 0]
             .groupby(["participant", "session", "episode_id"], as_index=False)
             .start_ms.min().rename(columns={"start_ms": "t_start"}))
    idx = {(r.participant, r.session, int(r.start_ms)): i
           for i, r in enumerate(universe.itertuples())}
    keep = []
    for r in first.itertuples():
        j = idx.get((r.participant, r.session, int(r.t_start) - LEAD_MS))
        if j is None:
            continue
        h = universe.iloc[j]
        if bool(h.watch_missing) or bool(h.bad10):
            continue
        keep.append({"participant": r.participant, "session": r.session,
                     "episode_id": int(r.episode_id), "t_start": int(r.t_start)})
    out = pd.DataFrame(keep)
    return (out.sort_values(["participant", "session", "t_start"]).reset_index(drop=True)
            if len(out) else out)
