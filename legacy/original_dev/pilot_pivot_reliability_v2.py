"""PIVOT CPU pilot: forecast 8-10 s ahead whether the watch HR output becomes unreliable.

Frozen geometry (TASKSPEC_V2):
    history H = [s, s+8000)          inputs from H only
    target  T = [s+10000, s+18000)   future window, 2 s lead, no overlap with H
    Y(T)     = 1 if the watch reports <4 valid HR in T, or |median watch HR - mean Polar HR| > 10 bpm

Modelling universe = pairs whose HISTORY window is reliable. That is the regime the science
question asks about: given that the watch works now, can PPG/ACC see the failure coming?
Persistence (B0) is reported on all pairs as the reference, and is constant-zero inside the
onset universe by construction, which is exactly the control we need.

No sealed access, no GPU, no tuning: one fixed C=1 balanced logistic regression, five
participant-grouped folds, imputation/scaling fitted on training folds only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hrguard import DEV, SEAL, group_macro_risk_coverage, risk_coverage, sha256_file

LEAD_MS = 10000
WINDOW_MS = 8000
STRIDE_MS = 2000
COOLDOWN_MS = 10000        # minimum spacing between two alarms for one participant
ALARM_HORIZON_MS = 10000   # alarm at tau covers failures starting in [tau, tau+10 s]
SEED = 20261103
BUDGETS_PER_HOUR = (5.0, 10.0, 20.0, 40.0)
RETENTIONS = (0.8, 0.6)

HR_STATE_FEATS = ["valid_hr_fraction", "watch_hr_last_age_ms", "vendor_hr_std", "vendor_hr_delta"]
ACC_FEATS = ["acc_motion"]
PPG_FEATS = ["ppg_concentration", "ppg_entropy", "ppg_peak_exists",
             "ppg_hr_disagree", "acc_ppg_overlap"]
M1_COLS = [f"f_{c}" for c in HR_STATE_FEATS + ACC_FEATS]
M2_COLS = [f"f_{c}" for c in HR_STATE_FEATS + ACC_FEATS + PPG_FEATS]
LOCOMOTOR_SESSIONS = {"running", "jogging", "walking"}
ARM_NAMES = ["B0_persistence", "B1_best_rule", "B2_acc_motion", "M1_hr_acc", "M2_plus_ppg",
             "R_random"]


def build_pairs(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["participant", "session", "start_ms"]).reset_index(drop=True)
    idx = {(r.participant, r.session, int(r.start_ms)): i for i, r in enumerate(df.itertuples())}
    rows = []
    for i, r in enumerate(df.itertuples()):
        j = idx.get((r.participant, r.session, int(r.start_ms) + LEAD_MS))
        if j is None:
            continue
        t = df.iloc[j]
        row = {"participant": r.participant, "session": r.session,
               "h_start": int(r.start_ms), "t_start": int(t.start_ms),
               "h_unreliable": bool(r.watch_missing or r.bad10),
               "h_valid_fraction": float(r.valid_hr_fraction),
               "h_n_watch_any": int(r.n_watch_any), "h_n_watch_valid": int(r.n_watch_valid),
               "t_unreliable": bool(t.y_unreliable > 0.5), "t_missing": bool(t.y_missing > 0.5),
               "t_error": bool(t.y_error > 0.5)}
        for c in HR_STATE_FEATS + ACC_FEATS + PPG_FEATS:
            row[f"f_{c}"] = float(getattr(r, c))
        rows.append(row)
    return pd.DataFrame(rows)


def episode_ids(universe: pd.DataFrame) -> pd.DataFrame:
    """Contiguous runs of unreliable windows in TARGET time, over the whole universe.

    Computed on the full window grid, not on the pair table, so a failure that began before
    any predictor existed is not re-labelled as a fresh onset further downstream.
    """
    u = universe.sort_values(["participant", "session", "start_ms"]).reset_index(drop=True)
    unrel = (u.y_unreliable > 0.5).to_numpy()
    eid, cur, prev_st = np.full(len(u), -1, dtype=int), None, None
    n = 0
    for i in range(len(u)):
        pid, sess, st = u.participant.iat[i], u.session.iat[i], int(u.start_ms.iat[i])
        if unrel[i]:
            if cur is None or (pid, sess) != (cur[0], cur[1]) or (st - prev_st) > STRIDE_MS + 500:
                cur, cur_id = (pid, sess), n
                n += 1
            eid[i] = cur_id
        else:
            cur = None
        prev_st = st
    return pd.DataFrame({"participant": u.participant, "session": u.session,
                         "start_ms": u.start_ms, "episode_id": eid})


def assign_episodes(pairs: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Attach the target-time episode id to every pair; -1 means 'no failure in T'."""
    ep = episode_ids(universe)
    ep = ep[ep.episode_id >= 0]
    m = pairs.merge(ep, left_on=["participant", "session", "t_start"],
                    right_on=["participant", "session", "start_ms"], how="left")
    out = pairs.copy()
    out["episode_id"] = m["episode_id"].fillna(-1).astype(int).to_numpy()
    return out


def onset_events(pairs: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Unreliable episodes whose FIRST target window had a predictor with a reliable history.

    Episodes whose first window has no history window (they begin within the first 10 s of a
    session) are not onsets: the failure was already present before anything could be seen.
    """
    ep = episode_ids(universe)
    first = (ep[ep.episode_id >= 0].groupby(["participant", "session", "episode_id"])
             .start_ms.min().rename("t_start").reset_index())
    j = first.merge(pairs[["participant", "session", "t_start", "h_unreliable"]],
                    on=["participant", "session", "t_start"], how="left")
    j = j[j.h_unreliable.notna()]
    j = j[j.h_unreliable.astype(bool) == False]  # noqa: E712
    n_win = (pairs[pairs.episode_id >= 0].groupby(["participant", "session", "episode_id"])
             .size().rename("n_windows").reset_index())
    j = j.merge(n_win, on=["participant", "session", "episode_id"], how="left")
    return (j[["participant", "session", "episode_id", "t_start", "n_windows"]]
            .sort_values(["participant", "session", "t_start"]).reset_index(drop=True))


def participant_hours(universe: pd.DataFrame, sessions=None) -> dict:
    u = universe if sessions is None else universe[~universe.session.isin(sessions)]
    out = {}
    for (pid, sess), g in u.groupby(["participant", "session"]):
        out[pid] = out.get(pid, 0.0) + (int(g.start_ms.max() - g.start_ms.min()) + WINDOW_MS) / 3.6e6
    return out


def _rank01(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(len(x), dtype=float)
    return r / max(len(x) - 1, 1)


def rule_scores(df: pd.DataFrame) -> dict:
    v = df.f_valid_hr_fraction.to_numpy(dtype=float)
    age = df.f_watch_hr_last_age_ms.to_numpy(dtype=float)
    age = np.where(np.isfinite(age), age, float(WINDOW_MS))
    std = np.where(np.isfinite(df.f_vendor_hr_std.to_numpy(dtype=float)),
                   df.f_vendor_hr_std.to_numpy(dtype=float), 0.0)
    dlt = np.where(np.isfinite(df.f_vendor_hr_delta.to_numpy(dtype=float)),
                   df.f_vendor_hr_delta.to_numpy(dtype=float), 0.0)
    return {"B1_rule_validfrac": 1.0 - v, "B1_rule_age": age, "B1_rule_std": std,
            "B1_rule_delta": dlt,
            "B1_rule_rankavg": np.mean([_rank01(1.0 - v), _rank01(age),
                                        _rank01(std), _rank01(dlt)], axis=0)}


def _sanitize(s):
    s = np.asarray(s, dtype=float)
    if np.isfinite(s).all():
        return s
    fill = np.nanmin(s) if np.isfinite(s).any() else 0.0
    return np.where(np.isfinite(s), s, fill)


def evaluate_alarms(pid_arr, tau_arr, score, onset_ev, hours, budgets):
    """Fixed-budget onset detection with a per-participant alarm cooldown.

    Alarms are taken greedily in descending score; an alarm is suppressed if another alarm
    for the same participant was raised less than COOLDOWN_MS earlier, and each participant
    receives at most budget x hours alarms. An alarm raised at tau is a true positive when
    some onset event starts in [tau, tau + ALARM_HORIZON_MS]; lead = t_start - tau.
    """
    score = _sanitize(score)
    ev_pid = onset_ev.participant.to_numpy()
    ev_key = list(zip(onset_ev.participant, onset_ev.session, onset_ev.episode_id))
    ev_t = onset_ev.t_start.to_numpy(dtype=float)
    out = {}
    order = np.argsort(-score, kind="stable")
    for b in budgets:
        k_budget = {p: int(round(b * h)) for p, h in hours.items()}
        used, placed_t, det = {}, {}, set()
        tp_lead, n_alarms, n_fa = [], 0, 0
        for i in order:
            p = pid_arr[i]
            if used.get(p, 0) >= k_budget.get(p, 0):
                continue
            tau = tau_arr[i]
            near = placed_t.get(p)
            if near and min(abs(tau - t) for t in near) < COOLDOWN_MS:
                continue
            used[p] = used.get(p, 0) + 1
            placed_t.setdefault(p, []).append(tau)
            n_alarms += 1
            m = (ev_pid == p) & (ev_t >= tau) & (ev_t <= tau + ALARM_HORIZON_MS)
            if m.any():
                j = int(np.flatnonzero(m)[np.argmin(ev_t[m])])
                tp_lead.append(float(ev_t[j] - tau))
                det.add(ev_key[j])
            else:
                n_fa += 1
        per_rec, per_fa = {}, {}
        for p, g in onset_ev.groupby("participant"):
            per_rec[p] = float(sum(1 for r in g.itertuples()
                                   if (r.participant, r.session, int(r.episode_id)) in det) / len(g))
        for p, h in hours.items():
            tp_p = sum(1 for k in det if k[0] == p)
            per_fa[p] = float((used.get(p, 0) - tp_p) / max(h, 1e-9))
        out[f"budget_{b:g}"] = {
            "alarms": int(n_alarms), "onset_events": int(len(onset_ev)),
            "events_detected": int(len(det)),
            "event_recall": float(len(det) / max(len(onset_ev), 1)),
            "macro_event_recall": float(np.mean(list(per_rec.values()))) if per_rec else None,
            "false_alarms": int(n_fa),
            "false_alarms_per_hour": float(n_fa / max(sum(hours.values()), 1e-9)),
            "macro_false_alarms_per_hour": float(np.mean(list(per_fa.values()))),
            "median_lead_ms": float(np.median(tp_lead)) if tp_lead else None,
            "mean_lead_ms": float(np.mean(tp_lead)) if tp_lead else None,
            "max_lead_ms": float(np.max(tp_lead)) if tp_lead else None,
            "n_lead_ge_4s": int(sum(1 for x in tp_lead if x >= 4000)),
            "n_lead_ge_8s": int(sum(1 for x in tp_lead if x >= 8000)),
            "detected_keys": [list(k) for k in sorted(det)],
            "per_participant_recall": {k: v for k, v in sorted(per_rec.items())},
            "per_participant_false_alarms_per_hour": {k: v for k, v in sorted(per_fa.items())}}
    return out


def per_subject_auprc(y, s, groups):
    out = {}
    for g in np.unique(groups):
        m = groups == g
        yy, ss = np.asarray(y)[m], _sanitize(np.asarray(s, dtype=float)[m])
        if yy.sum() == 0 or yy.sum() == len(yy):
            out[g] = None
        else:
            out[g] = float(average_precision_score(yy, ss))
    return out


def paired_bootstrap(diffs, higher_is_better=True, n_boot=10000, seed=SEED):
    """Paired participant-level bootstrap. `higher_is_better` sets what counts as a gain."""
    d = np.asarray([x for x in diffs if x is not None], dtype=float)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(d, zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
    except Exception:
        p = None
    sign = 1.0 if higher_is_better else -1.0
    gain = sign * d                       # positive = second arm is better
    pos = gain[gain > 0]
    top1 = float(pos.max() / pos.sum()) if len(pos) else 0.0
    top3 = float(np.sort(pos)[::-1][:3].sum() / pos.sum()) if len(pos) else 0.0
    return {"n": int(n), "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
            "ci95_mean_diff": [float(lo), float(hi)], "p_wilcoxon": p,
            "n_second_better": int((gain > 0).sum()), "n_second_worse": int((gain < 0).sum()),
            "n_tied": int((gain == 0).sum()),
            "top1_share_of_total_gain": top1, "top3_share_of_total_gain": top3}


def make_pipe():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, class_weight="balanced",
                                            max_iter=2000, random_state=SEED))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--receipt", required=True, type=Path)
    ap.add_argument("--universe", required=True, type=Path)
    ap.add_argument("--learnability", required=True, type=Path)
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    uni = pd.read_csv(a.universe)
    feats = pd.read_csv(a.features)
    rec = json.loads(a.receipt.read_text(encoding="utf-8"))
    if rec.get("state") != "PIVOT_FEATURES_EXTRACTED_NO_FIT":
        raise ValueError("Feature receipt state mismatch")
    if sha256_file(a.features) != rec["pivot_features_sha256"]:
        raise ValueError("Feature file changed after receipt")
    if not set(feats.participant.unique()).issubset(DEV):
        raise PermissionError("Sealed or unknown participant in the feature table")
    learn = json.loads(a.learnability.read_text(encoding="utf-8"))
    a.out.parent.mkdir(parents=True, exist_ok=True)

    pairs = assign_episodes(build_pairs(feats), uni)
    onset_ev = onset_events(pairs, uni)
    hours = participant_hours(uni)
    onset_pairs = pairs[~pairs.h_unreliable].reset_index(drop=True)
    pid_on = onset_pairs.participant.to_numpy()
    tau_on = onset_pairs.h_start.to_numpy(dtype=float) + WINDOW_MS
    y_on = onset_pairs.t_unreliable.to_numpy(dtype=int)

    # ---- folds identical for every arm
    folds_on = np.full(len(onset_pairs), -1, dtype=int)
    for fi, (_, iva) in enumerate(GroupKFold(n_splits=5).split(
            np.zeros((len(onset_pairs), 1)), y_on, groups=pid_on)):
        folds_on[iva] = fi
    onset_pairs["fold"] = folds_on
    subj_fold = {p: f for p, f in zip(pid_on, folds_on)}
    pairs["fold"] = np.array([subj_fold[p] for p in pairs.participant], dtype=int)

    cand = rule_scores(onset_pairs)
    cand_names = sorted(cand)
    scores_on = {n: np.full(len(onset_pairs), np.nan) for n in ARM_NAMES}
    scores_on["B0_persistence"] = np.zeros(len(onset_pairs))   # constant: history is reliable
    scores_on["B2_acc_motion"] = onset_pairs.f_acc_motion.to_numpy(dtype=float)
    # random-timing reference: how much recall a budget buys with no information at all
    scores_on["R_random"] = np.random.default_rng(SEED).permutation(len(onset_pairs)).astype(float)
    chosen, coef_by_fold, pipes = {}, {}, {}
    write_count = np.zeros(len(onset_pairs), dtype=int)

    # ---- INVERTED_GROUPKFOLD FIX -------------------------------------------------
    # `fi` labels the HELD-OUT group (folds_on[iva] = fi).  The v1 code fitted on
    # `folds_on == fi` (3-4 subjects) and scored `folds_on != fi` (12-13 subjects), i.e.
    # every model saw ~1/4 of the declared training budget.  Training is now the
    # complement of the held-out group and prediction is the held-out group only.
    fold_audit = {}
    for fi in range(5):
        va_sb = set(pid_on[folds_on == fi])
        tr_sb = set(pid_on[folds_on != fi])
        fold_audit[f"fold_{fi}"] = {"n_train_subjects": len(tr_sb), "n_val_subjects": len(va_sb),
                                    "train_subjects": sorted(tr_sb), "val_subjects": sorted(va_sb)}

    for fi in range(5):
        tr = np.flatnonzero(folds_on != fi)
        va = np.flatnonzero(folds_on == fi)
        yy = y_on[tr]
        best, best_name = -1.0, None
        for name in cand_names:
            s = _sanitize(cand[name][tr])
            ap_ = float(average_precision_score(yy, s))
            if ap_ > best:
                best, best_name = ap_, name
        chosen[f"fold_{fi}"] = {"rule": best_name, "train_auprc": round(best, 5),
                                "train_subjects": sorted(set(pid_on[tr])),
                                "n_train": int(len(tr)), "n_train_pos": int(yy.sum())}
        scores_on["B1_best_rule"][va] = _sanitize(cand[best_name][va])
        for tag, cols in (("M1_hr_acc", M1_COLS), ("M2_plus_ppg", M2_COLS)):
            est = clone(make_pipe()).fit(onset_pairs.iloc[tr][cols], yy)
            pipes[(tag, fi)] = est
            scores_on[tag][va] = est.predict_proba(onset_pairs.iloc[va][cols])[:, 1]
            coef_by_fold.setdefault(tag, {})[f"fold_{fi}"] = \
                {c: round(float(v), 4) for c, v in zip(cols, est[-1].coef_[0])}
        write_count[va] += 1
        # A3: training and validation subjects are disjoint, per fold
        assert not (set(pid_on[tr]) & set(pid_on[va])), f"fold {fi}: subject leakage"

    # ---- A1/A2/A4: partition, sizes, exact-once out-of-fold coverage
    all_subj = sorted(set(pid_on))
    val_seen = {p: 0 for p in all_subj}
    for fi in range(5):
        for p in set(pid_on[folds_on == fi]):
            val_seen[p] += 1
        n_v = len(set(pid_on[folds_on == fi]))
        n_t = len(set(pid_on[folds_on != fi]))
        assert 3 <= n_v <= 4 and 12 <= n_t <= 13, f"fold {fi}: unexpected split sizes {n_v}/{n_t}"
        assert n_v + n_t == len(all_subj), f"fold {fi}: partition broken"
    assert all(v == 1 for v in val_seen.values()), f"subjects not validated exactly once: {val_seen}"
    assert bool((write_count == 1).all()), "OOF written != once per row"
    nan_raw = {n: int(np.isnan(np.asarray(scores_on[n], dtype=float)).sum()) for n in ARM_NAMES}
    for n in ARM_NAMES:
        # raw-feature arms may carry NaN where PPG/ACC is unavailable; _sanitize ranks those last
        assert not np.isnan(_sanitize(scores_on[n])).any(), f"arm {n}: missing OOF score after sanitize"
    fold_audit["raw_nan_scores_before_sanitize"] = nan_raw

    fold_audit["n_subjects"] = len(all_subj)
    fold_audit["each_subject_validated_exactly_once"] = all(v == 1 for v in val_seen.values())
    fold_audit["oof_rows_written_exactly_once"] = bool((write_count == 1).all())
    fold_audit["train_val_disjoint_all_folds"] = True
    fold_audit["fix"] = "INVERTED_GROUPKFOLD corrected: fit on folds!=fi (12-13 subjects), score folds==fi (3-4)"

    # ---- metrics on the onset (history-reliable) universe
    summary, per_subject = {}, {}
    for name in ARM_NAMES:
        s = _sanitize(scores_on[name])
        ps = per_subject_auprc(y_on, s, pid_on)
        valid = {k: v for k, v in ps.items() if v is not None}
        summary[name] = {
            "onset_window_AUPRC": float(average_precision_score(y_on, s)),
            "onset_window_AUROC": float(roc_auc_score(y_on, s)),
            "onset_prevalence": float(y_on.mean()),
            "subject_macro_AUPRC": float(np.mean(list(valid.values()))),
            "subjects_scored": int(len(valid)),
            "subject_macro_risk_coverage": group_macro_risk_coverage(
                y_on, y_on.astype(float), s, pid_on, (1.0,) + RETENTIONS),
            "alarms": evaluate_alarms(pid_on, tau_on, s, onset_ev, hours, BUDGETS_PER_HOUR),
            "per_subject_AUPRC": {k: (None if v is None else float(v)) for k, v in sorted(ps.items())}}
        per_subject[name] = ps

    # ---- all-pairs reference: persistence regime (models fitted on history-reliable rows)
    y_all = pairs.t_unreliable.to_numpy(dtype=int)
    pid_all = pairs.participant.to_numpy()
    all_ref = {}
    for name, s in (("B0_persistence", pairs.h_unreliable.to_numpy(dtype=float)),):
        s = _sanitize(s)
        all_ref[name] = {"all_pairs_AUPRC": float(average_precision_score(y_all, s)),
                         "all_pairs_AUROC": float(roc_auc_score(y_all, s)),
                         "note": "persistence of the current state; the reference for all pairs"}
    for name in ("B1_best_rule", "B2_acc_motion", "M1_hr_acc", "M2_plus_ppg"):
        s_full = np.full(len(pairs), np.nan)
        for fi in range(5):
            # held-out rows of fold fi (v1 had this inverted and indexed a subset array
            # with positions from the full array)
            m = pairs.fold.to_numpy() == fi
            if name == "B2_acc_motion":
                s_full[m] = pairs.loc[m, "f_acc_motion"].to_numpy(dtype=float)
            elif name == "B1_best_rule":
                rule = chosen[f"fold_{fi}"]["rule"]
                src = rule_scores(pairs)[rule]
                s_full[m] = _sanitize(np.asarray(src)[np.flatnonzero(m)])
            else:
                cols = M1_COLS if name == "M1_hr_acc" else M2_COLS
                s_full[m] = pipes[(name, fi)].predict_proba(pairs.loc[m, cols])[:, 1]
        s = _sanitize(s_full)
        all_ref[name] = {"all_pairs_AUPRC": float(average_precision_score(y_all, s)),
                         "all_pairs_AUROC": float(roc_auc_score(y_all, s)),
                         "note": "fitted on history-reliable rows only; all-pairs use is out of regime"}
    summary["_all_pairs_reference"] = all_ref

    # ---- paired participant contrasts
    contrasts = {}
    for first, second in (("B1_best_rule", "M1_hr_acc"), ("M1_hr_acc", "M2_plus_ppg"),
                          ("B1_best_rule", "B2_acc_motion"), ("B2_acc_motion", "M1_hr_acc"),
                          ("B0_persistence", "M1_hr_acc")):
        key = f"{second}_minus_{first}"
        c = {}
        c["subject_macro_AUPRC"] = paired_bootstrap(
            [per_subject[second][p] - per_subject[first][p] for p in sorted(per_subject[first])
             if per_subject[first][p] is not None and per_subject[second][p] is not None])
        for b in BUDGETS_PER_HOUR:
            tag = f"budget_{b:g}"
            r1 = summary[first]["alarms"][tag]["per_participant_recall"]
            r2 = summary[second]["alarms"][tag]["per_participant_recall"]
            c[f"{tag}_recall"] = paired_bootstrap([r2[p] - r1[p] for p in sorted(r1)], True)
            f1 = summary[first]["alarms"][tag]["per_participant_false_alarms_per_hour"]
            f2 = summary[second]["alarms"][tag]["per_participant_false_alarms_per_hour"]
            c[f"{tag}_false_alarm_rate"] = paired_bootstrap([f2[p] - f1[p] for p in sorted(f1)], False)
        contrasts[key] = c

    # ---- control: is ACC only seeing locomotion? (activity used post-hoc only)
    mask_nl = ~onset_pairs.session.isin(LOCOMOTOR_SESSIONS).to_numpy()
    hours_nl = participant_hours(uni, LOCOMOTOR_SESSIONS)
    ev_nl = onset_ev[~onset_ev.session.isin(LOCOMOTOR_SESSIONS)].reset_index(drop=True)
    nonloc = {}
    for name in ("B2_acc_motion", "M1_hr_acc", "M2_plus_ppg", "B1_best_rule"):
        s = _sanitize(np.asarray(scores_on[name])[mask_nl])
        y = onset_pairs.t_unreliable.to_numpy(dtype=int)[mask_nl]
        auprc = float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else None
        auroc = float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None
        nonloc[name] = {"AUPRC": auprc, "AUROC": auroc,
                        "alarms": evaluate_alarms(onset_pairs.participant.to_numpy()[mask_nl],
                                                  tau_on[mask_nl], s, ev_nl, hours_nl,
                                                  (10.0, 20.0))}
    control = {"locomotor_sessions": sorted(LOCOMOTOR_SESSIONS),
               "nonlocomotor_onset_windows": int(mask_nl.sum()),
               "nonlocomotor_onset_positives": int(onset_pairs.t_unreliable.to_numpy()[mask_nl].sum()),
               "locomotor_onset_windows": int((~mask_nl).sum()),
               "locomotor_onset_positives": int(onset_pairs.t_unreliable.to_numpy()[~mask_nl].sum()),
               "onset_events_by_session": {k: int(v) for k, v in
                                           onset_ev.groupby("session").size().items()},
               "nonlocomotor_only": nonloc}
    # post-hoc session stratification of detection (activity labels used only here, never as input)
    by_session = {}
    ev_by_sess = onset_ev.groupby("session").size().to_dict()
    for b in (10.0, 20.0):
        tag = f"budget_{b:g}"
        for name in ARM_NAMES:
            hits = {}
            for k in summary[name]["alarms"][tag]["detected_keys"]:
                hits[k[1]] = hits.get(k[1], 0) + 1
            by_session.setdefault(tag, {})[name] = {
                s: {"events": int(ev_by_sess.get(s, 0)), "detected": int(hits.get(s, 0)),
                    "recall": float(hits.get(s, 0) / max(ev_by_sess.get(s, 0), 1))}
                for s in sorted(ev_by_sess)}
    control["detection_by_session"] = by_session

    # ---- is the ranking skill between sessions or within them? (decisive control)
    # A high pooled AUROC can come from "this is a jogging segment" without any timing
    # information. Centering the score inside each (participant, session) removes the
    # session-level level shift and leaves only within-segment temporal anticipation.
    adj = {}
    grp_key = list(zip(onset_pairs.participant, onset_pairs.session))
    for name in ARM_NAMES:
        s = _sanitize(scores_on[name])
        centered = s.copy()
        df_tmp = pd.DataFrame({"s": s, "y": y_on, "g": grp_key,
                               "participant": onset_pairs.participant.to_numpy()})
        for g, idx in df_tmp.groupby("g").groups.items():
            ii = np.asarray(idx)
            if len(ii) > 1:
                centered[ii] = s[ii] - s[ii].mean()
        per_sess = []
        for (p, sess), idx in df_tmp.groupby("g").groups.items():
            ii = np.asarray(idx)
            yy = y_on[ii]
            if 3 <= yy.sum() <= len(yy) - 3:
                per_sess.append({"participant": p, "session": sess,
                                 "auroc": float(roc_auc_score(yy, centered[ii])),
                                 "n": int(len(ii)), "pos": int(yy.sum())})
        adj[name] = {
            "session_adjusted_pooled_AUROC": float(roc_auc_score(y_on, centered)),
            "session_adjusted_pooled_AUPRC": float(average_precision_score(y_on, centered)),
            "macro_over_sessions_AUROC": float(np.mean([r["auroc"] for r in per_sess])),
            "sessions_scored": int(len(per_sess)),
            "sessions_AUROC_below_0.5": int(sum(1 for r in per_sess if r["auroc"] < 0.5)),
            "per_session_AUROC": sorted(per_sess, key=lambda r: -r["pos"]),
            "per_participant_session_adjusted_AUROC": {
                p: (None if not (3 <= y_on[np.asarray(ii)].sum() <= len(ii) - 3)
                    else float(roc_auc_score(y_on[np.asarray(ii)], centered[np.asarray(ii)])))
                for p, ii in df_tmp.groupby(df_tmp.participant).groups.items()}}
    control["session_adjusted"] = adj
    for first, second in (("B1_best_rule", "M1_hr_acc"), ("M1_hr_acc", "M2_plus_ppg"),
                          ("B1_best_rule", "B2_acc_motion"), ("B2_acc_motion", "M2_plus_ppg")):
        a1 = adj[first]["per_participant_session_adjusted_AUROC"]
        a2 = adj[second]["per_participant_session_adjusted_AUROC"]
        contrasts.setdefault(f"{second}_minus_{first}", {}) \
            ["session_adjusted_AUROC"] = paired_bootstrap(
            [a2[p] - a1[p] for p in sorted(a1) if a1[p] is not None and a2[p] is not None], True)

    # ---- event-clustering sensitivity: drop each participant's largest onset episode
    idx_keep = ~onset_ev.assign(
        n=onset_ev.n_windows).groupby("participant").n.rank(method="first", ascending=False).eq(1).to_numpy()
    ev_kept = onset_ev[idx_keep].reset_index(drop=True)
    sens = {"dropped_events": onset_ev[~idx_keep][["participant", "session", "n_windows"]]
            .to_dict(orient="records"),
            "onset_events_before": int(len(onset_ev)), "onset_events_after": int(len(ev_kept)),
            "alarms_after_drop": {n: evaluate_alarms(pid_on, tau_on, scores_on[n], ev_kept,
                                                     hours, BUDGETS_PER_HOUR)
                                  for n in ARM_NAMES}}

    # ---- OOF dump (one row per history-reliable pair)
    oof = onset_pairs[["participant", "session", "h_start", "t_start", "fold", "h_valid_fraction",
                       "h_n_watch_any", "h_n_watch_valid", "t_unreliable", "t_missing", "t_error",
                       "episode_id"]].copy()
    for name in ARM_NAMES:
        oof[f"score_{name}"] = _sanitize(scores_on[name])
    oof_path = a.out.with_name(a.out.stem + "_oof.csv")
    oof.to_csv(oof_path, index=False)

    result = {
        "state": "PIVOT_PILOT_DEV_ONLY_CVFIX_V2", "protocol": "Galaxy-HRGuard-v0.9-pivot",
        "seed": SEED,
        "cv_fix": {"defect": "INVERTED_GROUPKFOLD",
                   "v1_behaviour": "fitted on the 3-4 held-out subjects, scored the other 12-13",
                   "v2_behaviour": "fitted on the 12-13 complementary subjects, scored the 3-4 held-out",
                   "v1_code": "pilot_pilot_reliability.py", "v2_code": "pilot_pivot_reliability_v2.py",
                   "nothing_else_changed": ["TASKSPEC_V2", "seed", "features", "model config",
                                            "metric definitions", "fold partition"]},
        "fold_audit": fold_audit,
        "geometry": {"history_ms": WINDOW_MS, "lead_ms": LEAD_MS,
                     "alarm_time": "tau = start(H)+8000 ms; covers failures starting in [tau, tau+10000]",
                     "cooldown_ms": COOLDOWN_MS},
        "data": {"universe_windows": int(len(uni)), "pairs": int(len(pairs)),
                 "pairs_history_reliable": int(len(onset_pairs)),
                 "onset_windows": int(y_on.sum()), "onset_episodes": int(len(onset_ev)),
                 "participants": int(onset_pairs.participant.nunique()),
                 "participant_hours": {k: round(v, 4) for k, v in sorted(hours.items())},
                 "total_participant_hours": round(float(sum(hours.values())), 3),
                 "onset_events_per_participant": {k: int(v) for k, v in
                                                  onset_ev.groupby("participant").size().items()},
                 "episode_window_count_hist": {int(k): int(v) for k, v in
                                               onset_ev.n_windows.value_counts().sort_index().items()}},
        "folds": [{"fold": fi, "val_subjects": sorted(set(pid_on[folds_on == fi])),
                   "val_windows": int((folds_on == fi).sum()),
                   "val_onset_positives": int(y_on[folds_on == fi].sum())} for fi in range(5)],
        "B1_rule_selection_by_fold": chosen,
        "M1_M2_coefficients_by_fold": coef_by_fold,
        "summary": summary, "contrasts": contrasts,
        "acc_locomotion_control": control, "event_clustering_sensitivity": sens,
        "learnability_crosscheck": {"pairs": learn.get("history_to_future_pairs"),
                                    "onset_windows": learn.get("onset_windows"),
                                    "onset_episodes": learn.get("onset_episodes")},
        "evidence_sha256": {"features": sha256_file(a.features), "universe": sha256_file(a.universe),
                            "spec": sha256_file(a.spec), "learnability": sha256_file(a.learnability),
                            "oof": sha256_file(oof_path), "code": sha256_file(Path(__file__)),
                            "hrguard": sha256_file(Path(__file__).with_name("hrguard.py"))},
        "sealed_UNREAD": sorted(SEAL)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    ps = pd.DataFrame({f"AUPRC_{k}": v for k, v in per_subject.items()})
    ps.index.name = "participant"
    ps = ps.reset_index()
    for b in BUDGETS_PER_HOUR:
        tag = f"budget_{b:g}"
        ps[f"recall_{tag}_M2_plus_ppg"] = ps.participant.map(
            summary["M2_plus_ppg"]["alarms"][tag]["per_participant_recall"])
        ps[f"recall_{tag}_B1_best_rule"] = ps.participant.map(
            summary["B1_best_rule"]["alarms"][tag]["per_participant_recall"])
    ps.to_csv(a.out.with_name(a.out.stem + "_per_subject.csv"), index=False)

    print(json.dumps({"pairs": int(len(pairs)), "history_reliable_pairs": int(len(onset_pairs)),
                      "onset_windows": int(y_on.sum()), "onset_episodes": int(len(onset_ev)),
                      "hours": round(float(sum(hours.values())), 2),
                      "onset_AUPRC": {k: round(v["onset_window_AUPRC"], 4) for k, v in summary.items()
                                      if not k.startswith("_")},
                      "macro_AUPRC": {k: round(v["subject_macro_AUPRC"], 4) for k, v in summary.items()
                                      if not k.startswith("_")},
                      "recall@20": {k: v["alarms"]["budget_20"]["event_recall"]
                                    for k, v in summary.items() if not k.startswith("_")}}, indent=2))


if __name__ == "__main__":
    main()
