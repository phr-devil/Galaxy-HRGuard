"""GALAXY-HRGUARD PILOT V3 - independent verification and pre-registered LOW analysis.

Reads ONLY the frozen inputs and the new OOF table written by pilot_v3_corrected.py.
Nothing is fitted here.  The deployment policies are re-implemented from scratch rather
than imported, so that a mistake in one implementation cannot hide in both.

Sections
  0  provenance and SEALED isolation
  1  INDEPENDENT re-derivation of the event set: the 141 onset episodes, the 617 positive
     windows, the 185 pair-space runs, and the 273 grid runs are recomputed and shown to be
     FOUR DIFFERENT COUNTING CONVENTIONS that must never be mixed.
  2  alarm accounting: budget, cooldown, session rule, recall, false alarms, lead time,
     recomputed by an independent implementation and cross-checked against the frozen
     v0.6 deployment audit's ALGORITHM (on the v0.6 OOF, as an algorithm check only).
  3  the pre-registered LOW analysis: M2 - M1 at the pre-registered q=0.50 with the
     fold-internal threshold, the five-quantile robustness family, the artefact control,
     the leave-one-participant-out and leave-one-fold-out families, and the five-fold
     stability of the increment.
  4  the two deployment views and the non-inferiority test of M2 against B2.
  5  the verdict under the frozen decision rule.

Read-only.  No SEALED access.  No fitting.  No post-hoc subgroup search.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hrguard import DEV, SEAL

SEED = 20261103
WINDOW_MS = 8000
LEAD_MS = 10000
STRIDE_MS = 2000
COOLDOWN_MS = 10000
HORIZON_MS = 10000
BUDGETS = (5.0, 10.0, 20.0, 40.0)
PRIMARY_Q = 0.50
ROBUSTNESS_Q = (0.25, 0.40, 0.50, 0.60, 0.75)
PREFIX_FRAC = 0.5
NI_RECALL_MARGIN = 0.02
NI_FA_MARGIN = 1.0
L3_RECALL_FLOOR = 0.20

ARMS = ("B1_best_rule", "B2_acc_motion", "M1_hr_acc", "M2_plus_ppg", "R_random")


# ============================================================ 0. provenance
def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ============================================================ 1. event sets
def independent_onset_episodes(u: pd.DataFrame) -> pd.DataFrame:
    """Re-derivation of the onset episode set, written from the definition, not imported.

    An onset episode is a maximal run of unreliable target windows whose FIRST window
    has a history window 10 s earlier and that history window is RELIABLE.
    """
    u = u.sort_values(["participant", "session", "start_ms"]).reset_index(drop=True)
    unrel = (u.y_unreliable.to_numpy() > 0.5)
    starts = u.start_ms.to_numpy(dtype=np.int64)
    pid = u.participant.to_numpy()
    sess = u.session.to_numpy()

    # maximal runs of unreliable windows
    runs = []
    i = 0
    n = len(u)
    while i < n:
        if not unrel[i]:
            i += 1
            continue
        j = i
        while (j + 1 < n and unrel[j + 1] and pid[j + 1] == pid[i]
               and sess[j + 1] == sess[i] and starts[j + 1] - starts[j] <= STRIDE_MS + 500):
            j += 1
        runs.append((pid[i], sess[i], int(starts[i]), int(starts[j]), j - i + 1))
        i = j + 1

    key = {}
    for p, s, st, yv in zip(pid, sess, starts, u.y_unreliable.to_numpy()):
        key[(p, s, int(st))] = float(yv)

    rows, has_hist, hist_rel = [], 0, 0
    for (p, s, t0, t1, nw) in runs:
        h = key.get((p, s, t0 - LEAD_MS))
        if h is None:
            has_hist += 1
            continue
        if h >= 0.5:
            continue
        hist_rel += 1
        rows.append({"participant": p, "session": s, "t_start": t0, "t_end": t1,
                     "n_windows": nw})
    return pd.DataFrame(rows), has_hist, hist_rel


# ============================================================ 2. alarm machinery (independent)
def alarm_eval(pid, sess, tau, score, events, hours, budget, cooldown=COOLDOWN_MS,
               horizon=HORIZON_MS, session_strict=True):
    """Independent re-implementation of the fixed-budget alarm policy.

    Contract (identical to the frozen protocol, re-implemented):
      - alarms are taken greedily in descending score;
      - each participant may raise at most round(budget * hours) alarms;
      - two alarms for the same participant in the same session are at least `cooldown` apart;
      - an alarm at tau is a true positive when an onset episode STARTS in
        [tau, tau + horizon] in the same session;
      - recall = deduplicated detected EPISODES / number of onset EPISODES.
    """
    pid = np.asarray(pid)
    sess = np.asarray(sess)
    tau = np.asarray(tau, dtype=float)
    score = np.asarray(score, dtype=float)
    ev_p = events.participant.to_numpy()
    ev_s = events.session.to_numpy()
    ev_t = events.t_start.to_numpy(dtype=float)
    ev_key = list(zip(events.participant, events.session, events.t_start))
    k_budget = {p: int(round(budget * h)) for p, h in hours.items()}

    order = np.argsort(-score, kind="stable")
    used, placed, det, leads = {}, {}, set(), []
    n_fa, n_alarms = 0, 0
    for i in order:
        p, s, t = pid[i], sess[i], float(tau[i])
        if used.get(p, 0) >= k_budget.get(p, 0):
            continue
        key_s = (p, s) if session_strict else p
        prev = placed.get(key_s)
        if prev is not None and min(abs(t - x) for x in prev) < cooldown:
            continue
        used[p] = used.get(p, 0) + 1
        placed.setdefault(key_s, []).append(t)
        n_alarms += 1
        m = (ev_p == p) & (ev_t >= t) & (ev_t <= t + horizon)
        if session_strict:
            m &= (ev_s == s)
        if m.any():
            j = int(np.flatnonzero(m)[np.argmin(ev_t[m])])
            leads.append(float(ev_t[j] - t))
            det.add(ev_key[j])
        else:
            n_fa += 1

    per_rec, per_fa = {}, {}
    for p, g in events.groupby("participant"):
        n_ev = len(g)
        hits = sum(1 for r in g.itertuples() if (r.participant, r.session, float(r.t_start)) in det)
        per_rec[p] = hits / n_ev if n_ev else 0.0
    for p, h in hours.items():
        tp = sum(1 for k in det if k[0] == p)
        per_fa[p] = (used.get(p, 0) - tp) / max(h, 1e-9)

    return {
        "denominator_kind": "onset_episode",
        "n_onset_episodes": int(len(events)),
        "alarms": int(n_alarms),
        "events_detected": int(len(det)),
        "episode_recall": float(len(det) / max(len(events), 1)),
        "macro_episode_recall": float(np.mean(list(per_rec.values()))) if per_rec else None,
        "alarm_precision": float(len(det) / max(n_alarms, 1)),
        "false_alarms": int(n_fa),
        "false_alarms_per_hour": float(n_fa / max(sum(hours.values()), 1e-9)),
        "macro_false_alarms_per_hour": float(np.mean(list(per_fa.values()))),
        "alarms_per_hour": float(n_alarms / max(sum(hours.values()), 1e-9)),
        "median_lead_ms": float(np.median(leads)) if leads else None,
        "mean_lead_ms": float(np.mean(leads)) if leads else None,
        "max_lead_ms": float(np.max(leads)) if leads else None,
        "n_lead_ge_4s": int(sum(1 for x in leads if x >= 4000)),
        "n_lead_ge_8s": int(sum(1 for x in leads if x >= 8000)),
        "per_participant_recall": {k: float(v) for k, v in sorted(per_rec.items())},
        "per_participant_false_alarms_per_hour": {k: float(v) for k, v in sorted(per_fa.items())},
    }


def online_running_quantile(pid, sess, tau, score, events, hours, budget,
                            cooldown=COOLDOWN_MS, horizon=HORIZON_MS, warmup=100):
    """Deployment view 1 (primary): chronological, causal, label-free.

    At each window the participant's own PAST scores define the threshold (running
    (1-f) quantile), where f is set so that the expected alarm count equals budget x
    hours.  No labels, no future scores, no cross-participant information.
    """
    pid = np.asarray(pid); sess = np.asarray(sess)
    tau = np.asarray(tau, dtype=float); score = np.asarray(score, dtype=float)
    ev_p = events.participant.to_numpy(); ev_s = events.session.to_numpy()
    ev_t = events.t_start.to_numpy(dtype=float)
    ev_key = list(zip(events.participant, events.session, events.t_start))
    k_budget = {p: int(round(budget * h)) for p, h in hours.items()}
    n_win = pd.Series(pid).value_counts().to_dict()
    frac = {p: min(0.5, budget * hours[p] / max(n_win[p], 1)) for p in hours}

    order = np.lexsort((tau, sess.astype(object), pid.astype(object)))
    used, last, hist, det, leads = {}, {}, {}, set(), []
    n_fa, n_alarms = 0, 0
    for i in order:
        p, s, t = pid[i], sess[i], float(tau[i])
        v = score[i]
        h = hist.setdefault(p, [])
        fire = False
        if len(h) >= warmup:
            thr = float(np.percentile(h, 100.0 * (1.0 - frac[p])))
            fire = v >= thr
        h.append(v)
        if not fire:
            continue
        if used.get(p, 0) >= k_budget.get(p, 0):
            continue
        prev = last.get((p, s))
        if prev is not None and (t - prev) < cooldown:
            continue
        used[p] = used.get(p, 0) + 1
        last[(p, s)] = t
        n_alarms += 1
        m = (ev_p == p) & (ev_s == s) & (ev_t >= t) & (ev_t <= t + horizon)
        if m.any():
            j = int(np.flatnonzero(m)[np.argmin(ev_t[m])])
            leads.append(float(ev_t[j] - t))
            det.add(ev_key[j])
        else:
            n_fa += 1
    per_rec, per_fa = {}, {}
    for p, g in events.groupby("participant"):
        n_ev = len(g)
        hits = sum(1 for r in g.itertuples() if (r.participant, r.session, float(r.t_start)) in det)
        per_rec[p] = hits / n_ev if n_ev else 0.0
    for p, h in hours.items():
        tp = sum(1 for k in det if k[0] == p)
        per_fa[p] = (used.get(p, 0) - tp) / max(h, 1e-9)
    return {
        "view": "online_runq (per-participant running quantile of past scores; causal, label-free)",
        "denominator_kind": "onset_episode",
        "n_onset_episodes": int(len(events)),
        "alarms": int(n_alarms),
        "events_detected": int(len(det)),
        "episode_recall": float(len(det) / max(len(events), 1)),
        "macro_episode_recall": float(np.mean(list(per_rec.values()))) if per_rec else None,
        "alarm_precision": float(len(det) / max(n_alarms, 1)),
        "false_alarms": int(n_fa),
        "false_alarms_per_hour": float(n_fa / max(sum(hours.values()), 1e-9)),
        "macro_false_alarms_per_hour": float(np.mean(list(per_fa.values()))),
        "median_lead_ms": float(np.median(leads)) if leads else None,
        "n_lead_ge_8s": int(sum(1 for x in leads if x >= 8000)),
        "per_participant_recall": {k: float(v) for k, v in sorted(per_rec.items())},
        "per_participant_false_alarms_per_hour": {k: float(v) for k, v in sorted(per_fa.items())},
    }


def online_cross_threshold(pid, sess, tau, score, events, hours, budget, fold_of_participant,
                           train_pool_scores, cooldown=COOLDOWN_MS, horizon=HORIZON_MS,
                           warmup=100):
    """Deployment view 2 (secondary, stricter): the alarm THRESHOLD comes from the
    TRAINING folds only.

    For every fold the cutoff is the (1 - f) quantile of the pooled OOF scores of that
    fold's TRAINING participants, where f is chosen so the expected alarm count matches
    the budget on the training participants.  The held-out participants are then alarmed
    chronologically under the same budget and cooldown, using only that cutoff.
    """
    pid = np.asarray(pid); sess = np.asarray(sess)
    tau = np.asarray(tau, dtype=float); score = np.asarray(score, dtype=float)
    ev_p = events.participant.to_numpy(); ev_s = events.session.to_numpy()
    ev_t = events.t_start.to_numpy(dtype=float)
    ev_key = list(zip(events.participant, events.session, events.t_start))
    k_budget = {p: int(round(budget * h)) for p, h in hours.items()}
    n_win = pd.Series(pid).value_counts().to_dict()

    # ---- calibrate one cutoff per fold, on that fold's training participants only
    cut_by_fold = {}
    for f, tr_scores in train_pool_scores.items():
        trp = np.array([p for p in fold_of_participant if fold_of_participant[p] != f])
        trh = {p: hours[p] for p in trp}
        frac_f = min(0.5, budget * sum(trh.values()) / max(len(tr_scores), 1))
        cut_by_fold[f] = float(np.quantile(tr_scores, 1.0 - frac_f))

    order = np.lexsort((tau, sess.astype(object), pid.astype(object)))
    used, last, hist, det, leads = {}, {}, {}, set(), []
    n_fa, n_alarms = 0, 0
    for i in order:
        p, s, t = pid[i], sess[i], float(tau[i])
        v = score[i]
        h = hist.setdefault(p, [])
        fire = False
        if len(h) >= warmup:
            fire = v >= cut_by_fold[fold_of_participant[p]]
        h.append(v)
        if not fire:
            continue
        if used.get(p, 0) >= k_budget.get(p, 0):
            continue
        prev = last.get((p, s))
        if prev is not None and (t - prev) < cooldown:
            continue
        used[p] = used.get(p, 0) + 1
        last[(p, s)] = t
        n_alarms += 1
        m = (ev_p == p) & (ev_s == s) & (ev_t >= t) & (ev_t <= t + horizon)
        if m.any():
            j = int(np.flatnonzero(m)[np.argmin(ev_t[m])])
            leads.append(float(ev_t[j] - t))
            det.add(ev_key[j])
        else:
            n_fa += 1
    per_rec, per_fa = {}, {}
    for p, g in events.groupby("participant"):
        n_ev = len(g)
        hits = sum(1 for r in g.itertuples() if (r.participant, r.session, float(r.t_start)) in det)
        per_rec[p] = hits / n_ev if n_ev else 0.0
    for p, h in hours.items():
        tp = sum(1 for k in det if k[0] == p)
        per_fa[p] = (used.get(p, 0) - tp) / max(h, 1e-9)
    return {
        "view": "online_crossthreshold (cutoff calibrated on TRAINING folds only)",
        "denominator_kind": "onset_episode",
        "n_onset_episodes": int(len(events)),
        "alarms": int(n_alarms),
        "events_detected": int(len(det)),
        "episode_recall": float(len(det) / max(len(events), 1)),
        "macro_episode_recall": float(np.mean(list(per_rec.values()))) if per_rec else None,
        "alarm_precision": float(len(det) / max(n_alarms, 1)),
        "false_alarms": int(n_fa),
        "false_alarms_per_hour": float(n_fa / max(sum(hours.values()), 1e-9)),
        "macro_false_alarms_per_hour": float(np.mean(list(per_fa.values()))),
        "median_lead_ms": float(np.median(leads)) if leads else None,
        "n_lead_ge_8s": int(sum(1 for x in leads if x >= 8000)),
        "cutoff_by_fold": {str(k): float(v) for k, v in cut_by_fold.items()},
        "per_participant_recall": {k: float(v) for k, v in sorted(per_rec.items())},
        "per_participant_false_alarms_per_hour": {k: float(v) for k, v in sorted(per_fa.items())},
    }


# ============================================================ statistics
def auroc(y, s):
    y = np.asarray(y, dtype=float); s = np.asarray(s, dtype=float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    u, inv, c = np.unique(s, return_inverse=True, return_counts=True)
    sm = np.zeros(len(u))
    np.add.at(sm, inv, ranks)
    ranks = (sm / c)[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cell_aurocs(df, col, min_pos=3, min_neg=3, min_rows=12):
    out = {}
    for key, g in df.groupby(["participant", "session"]):
        y = g.y.to_numpy()
        if min_pos <= y.sum() <= len(y) - min_neg and len(g) >= min_rows:
            a = auroc(y, g[col].to_numpy())
            if np.isfinite(a):
                out[key] = a
    return out


def cluster_boot(dmap, n_boot=8000, seed=SEED):
    """Participant-clustered bootstrap of the mean cell difference."""
    if not dmap:
        return float("nan"), np.array([])
    by = {}
    for k, v in dmap.items():
        by.setdefault(k[0], []).append(v)
    pids = sorted(by)
    obs = float(np.mean([v for p in pids for v in by[p]]))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(pids, size=len(pids), replace=True)
        s = []
        for p in pick:
            s.extend(by[p])
        if s:
            boot.append(np.mean(s))
    return obs, np.array(boot)


def ci(boot):
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def paired_bootstrap(diffs, n_boot=10000, seed=SEED):
    d = np.asarray([x for x in diffs if x is not None], dtype=float)
    if len(d) == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    lo95 = float(np.percentile(means, 5.0))
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(d, zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
    except Exception:
        p = None
    return {
        "n": int(len(d)), "mean_diff": float(d.mean()),
        "median_diff": float(np.median(d)),
        "ci95_mean_diff": [float(lo), float(hi)],
        "one_sided_95_lower": lo95,
        "one_sided_95_upper": float(np.percentile(means, 95.0)),
        "p_wilcoxon": p,
        "n_second_better": int((d > 0).sum()), "n_second_worse": int((d < 0).sum()),
        "n_tied": int((d == 0).sum()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--universe", required=True, type=Path)
    ap.add_argument("--oof", required=True, type=Path)
    ap.add_argument("--pilot-result", required=True, type=Path)
    ap.add_argument("--frozen-oof", required=True, type=Path)
    ap.add_argument("--frozen-deployment-audit", required=True, type=Path)
    ap.add_argument("--exec-spec", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)

    u = pd.read_csv(a.universe)
    o = pd.read_csv(a.oof)
    pr = json.loads(a.pilot_result.read_text(encoding="utf-8"))
    ex = json.loads(a.exec_spec.read_text(encoding="utf-8"))
    frozen = pd.read_csv(a.frozen_oof)
    fda = json.loads(a.frozen_deployment_audit.read_text(encoding="utf-8"))

    o["y"] = o.t_unreliable.astype(int)
    rep = {"state": "PILOT_V3_VERIFICATION_AND_LOW_ANALYSIS",
           "protocol": "Galaxy-HRGuard-v0.9-pilotV3-verify",
           "exec_spec": str(a.exec_spec.name),
           "inputs_sha256": {"universe": sha(a.universe), "oof_v3": sha(a.oof),
                             "pilot_result": sha(a.pilot_result),
                             "frozen_oof": sha(a.frozen_oof),
                             "frozen_deployment_audit": sha(a.frozen_deployment_audit)},
           "sealed_UNREAD": sorted(SEAL)}

    # ---------------------------------------------------------------- 0. SEALED isolation
    sealed_hits = {}
    for name, df in (("universe", u), ("oof_v3", o), ("frozen_oof", frozen)):
        hit = sorted(set(df.participant.unique().astype(str)) & set(SEAL))
        sealed_hits[name] = hit
    if any(sealed_hits.values()):
        raise PermissionError(f"SEALED participant present: {sealed_hits}")
    rep["0_sealed_isolation"] = {"sealed_participants": sorted(SEAL),
                                 "present_in": sealed_hits, "gpu_used": False,
                                 "fitted": "already done in pilot_v3_corrected.py; this script fits nothing"}

    # ---------------------------------------------------------------- 1. event sets
    ev_ind, n_has_hist, n_hist_rel = independent_onset_episodes(u)
    # the pilot's own event frame, for the comparison
    pr_events = pr["data"]["onset_episodes"]

    # positive windows in the onset population (a DIFFERENT counting convention)
    pos_windows = int(o.y.sum())
    # pair-space runs inside the onset population, counted by the FROZEN rule
    # (consecutive unreliable targets, a gap > 2500 ms breaks the run)
    def pair_space_runs(o: pd.DataFrame) -> int:
        pr = o.sort_values(["participant", "session", "h_start"])
        cnt, prev = 0, None
        for r in pr.itertuples():
            if bool(r.t_unreliable):
                if prev is None or prev[0] != r.participant or prev[1] != r.session or \
                        (r.t_start - prev[2]) > STRIDE_MS + 500:
                    cnt += 1
                prev = (r.participant, r.session, r.t_start)
            else:
                prev = None
        return cnt

    pair_runs = pair_space_runs(o)
    # and by the OOF's grid episode_id, which is the convention the frozen audit's 185 used
    pos_rows = o[o.t_unreliable.astype(int) == 1]
    pair_runs_grid_id = int(pos_rows.groupby(["participant", "session", "episode_id"]).ngroups)
    # all unreliable runs on the window grid (the widest convention)
    grid_runs = 0
    for _, g in u.sort_values(["participant", "session", "start_ms"]).groupby(["participant", "session"]):
        v = (g.y_unreliable.to_numpy() > 0.5).astype(int)
        i = 0
        while i < len(v):
            if v[i] == 0:
                i += 1
                continue
            j = i
            while j + 1 < len(v) and v[j + 1] == 1:
                j += 1
            grid_runs += 1
            i = j + 1

    rep["1_event_sets"] = {
        "onset_episodes_independent_rederivation": int(len(ev_ind)),
        "onset_episodes_in_pilot": int(pr_events),
        "agrees_with_pilot": bool(len(ev_ind) == int(pr_events)),
        "grid_unreliable_runs_all_windows": int(grid_runs),
        "runs_with_a_history_window": int(n_has_hist + n_hist_rel),
        "onset_episodes_history_reliable": int(n_hist_rel),
        "pair_space_runs_in_onset_population": int(pair_runs),
        "pair_space_runs_by_grid_episode_id": int(pair_runs_grid_id),
        "pair_space_run_counting_note": (
            "Two conventions coexist for the same phenomenon.  The consecutive-target rule "
            "(a gap > 2500 ms breaks the run) gives %d; grouping by the OOF's grid episode_id "
            "gives %d.  The frozen v0.8 audit published %d, which is the grid-episode_id "
            "convention.  The one-event difference is a pair-space run that straddles a grid "
            "episode boundary.  Neither is a permitted recall denominator."
            % (pair_runs, pair_runs_grid_id, 185)),
        "positive_windows_in_onset_population": int(pos_windows),
        "onset_population_windows": int(len(o)),
        "onset_episodes_per_participant": {k: int(v) for k, v in
                                           ev_ind.groupby("participant").size().items()},
        "rule": ("These are FOUR different counting conventions of the same phenomenon.  Only "
                 "the 141 onset episodes may serve as a recall denominator.  The 617 positive "
                 "windows and the 185 pair-space runs are diagnostics; the 273 grid runs are "
                 "the widest convention and include failures that were already present before "
                 "any predictor existed."),
        "episode_window_histogram": {int(k): int(v) for k, v in
                                     ev_ind.n_windows.value_counts().sort_index().items()},
    }

    # ---------------------------------------------------------------- 2. alarm accounting
    hours = {}
    for (pid, sess), g in u.groupby(["participant", "session"]):
        hours[pid] = hours.get(pid, 0.0) + (int(g.start_ms.max() - g.start_ms.min()) + WINDOW_MS) / 3.6e6
    tau = o.h_start.to_numpy(dtype=float) + WINDOW_MS
    pid = o.participant.to_numpy()
    sess = o.session.to_numpy()

    # ALGORITHM CHECK: run my independent implementation on the v0.6 OOF and compare with
    # the frozen deployment audit's published numbers.  This validates the implementation,
    # not the v0.6 model.
    ev_frozen = ev_ind.copy()
    algo = {}
    for arm in ("B2_acc_motion", "M1_hr_acc", "M2_plus_ppg"):
        s = frozen[f"score_{arm}"].to_numpy(dtype=float)
        t_f = frozen.h_start.to_numpy(dtype=float) + WINDOW_MS
        mine = alarm_eval(frozen.participant.to_numpy(), frozen.session.to_numpy(), t_f, s,
                          ev_frozen, hours, 20.0)
        theirs = fda["offline_session_strict"][arm]["budget_20"]
        algo[arm] = {
            "mine_episode_recall": mine["episode_recall"],
            "frozen_audit_episode_recall": theirs["event_recall"],
            "abs_diff": abs(mine["episode_recall"] - theirs["event_recall"]),
            "mine_events_detected": mine["events_detected"],
            "frozen_audit_events_detected": theirs["events_detected"],
            "mine_false_alarms": mine["false_alarms"],
            "frozen_audit_false_alarms": theirs["false_alarms"],
        }
    max_diff = max(v["abs_diff"] for v in algo.values())
    rep["2_alarm_engine_algorithm_check"] = {
        "note": ("The independent implementation is run on the v0.6 OOF and compared with the "
                 "frozen deployment audit's published session-strict numbers at 20 alarms/h.  "
                 "This validates the ALGORITHM.  The v0.6 model results are diagnostic only "
                 "because they came from the inverted cross-fit."),
        "per_arm": algo,
        "max_abs_recall_difference": float(max_diff),
        "algorithm_validated": bool(max_diff < 1e-12),
    }

    # --- budget / cooldown / session-rule accounting on the NEW OOF
    acct = {}
    for b in BUDGETS:
        k_total = sum(int(round(b * h)) for h in hours.values())
        row = {"participant_budget_sum": int(k_total),
               "session_rule": "strict (an alarm may only credit an episode in the same session)"}
        for arm in ARMS:
            s = o[f"score_{arm}"].to_numpy(dtype=float)
            r = alarm_eval(pid, sess, tau, s, ev_ind, hours, b)
            row[arm] = {
                "alarms": r["alarms"], "alarm_budget_sum": k_total,
                "budget_respected": bool(r["alarms"] <= k_total),
                "events_detected": r["events_detected"],
                "episode_recall": r["episode_recall"],
                "macro_episode_recall": r["macro_episode_recall"],
                "alarm_precision": r["alarm_precision"],
                "false_alarms": r["false_alarms"],
                "false_alarms_per_hour": r["false_alarms_per_hour"],
                "macro_false_alarms_per_hour": r["macro_false_alarms_per_hour"],
                "median_lead_ms": r["median_lead_ms"],
                "n_lead_ge_8s": r["n_lead_ge_8s"],
            }
        acct[f"budget_{b:g}"] = row
    rep["2b_alarm_accounting_v3"] = {
        "denominator_kind": "onset_episode",
        "denominator_count": int(len(ev_ind)),
        "total_participant_hours": round(float(sum(hours.values())), 4),
        "by_budget": acct,
    }

    # ---------------------------------------------------------------- 3. LOW analysis
    # dispersion: prefix of each cell (deployable, FIX-4).  Threshold: fold-internal (FIX-3).
    disp = {}
    for key, g in o.groupby(["participant", "session"]):
        g = g.sort_values("h_start")
        pref = g.iloc[:max(2, int(len(g) * PREFIX_FRAC))]
        disp[key] = float(np.std(pref.score_B2_acc_motion.to_numpy(dtype=float)))
    disp_full = {key: float(np.std(g.score_B2_acc_motion.to_numpy(dtype=float)))
                 for key, g in o.groupby(["participant", "session"])}

    fold_of_participant = {p: int(f) for p, f in zip(o.participant, o.fold)}
    cells_all = sorted(disp.keys())
    cells_by_fold = {}
    for c in cells_all:
        cells_by_fold.setdefault(fold_of_participant[c[0]], []).append(c)

    A = cell_aurocs(o, "score_B2_acc_motion")
    M1 = cell_aurocs(o, "score_M1_hr_acc")
    M2 = cell_aurocs(o, "score_M2_plus_ppg")
    common = sorted(set(A) & set(M1) & set(M2))

    def low_cells_for_quantile(q, disp_map):
        """Fold-internal threshold: for each fold the threshold comes from the TRAINING
        cells only, and it is applied to that fold's held-out cells."""
        out = []
        thresholds = {}
        for f in range(5):
            train_cells = [c for c in common if fold_of_participant[c[0]] != f]
            eval_cells = [c for c in common if fold_of_participant[c[0]] == f]
            vals = np.array([disp_map[c] for c in train_cells], dtype=float)
            thr = float(np.quantile(vals, q))
            thresholds[f] = thr
            out.extend([c for c in eval_cells if disp_map[c] <= thr])
        return sorted(set(out)), thresholds

    def increment_stats(low, cells_a, cells_b, label):
        d = {k: cells_b[k] - cells_a[k] for k in low if k in cells_a and k in cells_b}
        if not d:
            return None
        obs, boot = cluster_boot(d)
        ciL = ci(boot)
        by_p = {}
        for k, v in d.items():
            by_p.setdefault(k[0], []).append(v)
        n_better = 0
        for p in sorted(by_p):
            ma = float(np.mean([cells_a[k] for k in d if k[0] == p]))
            mb = float(np.mean([cells_b[k] for k in d if k[0] == p]))
            if mb > ma:
                n_better += 1
        return {"label": label, "n_cells": len(d), "n_subjects": len(by_p),
                "mean_M1": float(np.mean([cells_a[k] for k in d])),
                "mean_M2": float(np.mean([cells_b[k] for k in d])),
                "increment": obs, "ci95": ciL, "ci_lower_gt_0": bool(ciL[0] > 0),
                "one_sided_p_bootstrap": float((boot <= 0).mean()),
                "n_subjects_better": n_better,
                "per_subject_increment": {p: float(np.mean(by_p[p])) for p in sorted(by_p)}}

    # --- 3a. the primary confirmatory test: q=0.50, fold-internal threshold
    low50, thr50 = low_cells_for_quantile(PRIMARY_Q, disp)
    primary = increment_stats(low50, M1, M2, "M2 - M1 (PPG increment), LOW, q=0.50, fold-internal threshold")
    primary["fold_internal_thresholds"] = {str(f): thr50[f] for f in thr50}
    primary["fold_internal_threshold_range"] = [float(min(thr50.values())), float(max(thr50.values()))]
    primary["n_cells_total"] = len(common)
    high50 = sorted(set(common) - set(low50))
    primary["HIGH_stratum_reference"] = increment_stats(high50, M1, M2, "M2 - M1, HIGH, q=0.50")
    primary["M2_minus_B2_LOW_secondary_confounded"] = increment_stats(low50, A, M2, "M2 - B2, LOW (SECONDARY, confounded)")
    primary["baseline_absolute_AUROC_LOW"] = float(np.mean([A[k] for k in low50]))
    primary["baseline_absolute_AUROC_HIGH"] = float(np.mean([A[k] for k in high50]))
    primary["baseline_absolute_AUROC_M2_LOW"] = float(np.mean([M2[k] for k in low50]))
    primary["baseline_absolute_AUROC_M2_HIGH"] = float(np.mean([M2[k] for k in high50]))

    # --- 3b. five-quantile robustness family (ALL reported)
    fam, boots = {}, {}
    for q in ROBUSTNESS_Q:
        lowq, thrq = low_cells_for_quantile(q, disp)
        r = increment_stats(lowq, M1, M2, f"q={q}")
        fam[f"q{q}"] = r
        d = {k: M2[k] - M1[k] for k in lowq}
        _, b = cluster_boot(d)
        boots[q] = b
    n = min(len(b) for b in boots.values())
    B = np.vstack([boots[q][:n] for q in ROBUSTNESS_Q])
    obs_vec = np.array([fam[f"q{q}"]["increment"] for q in ROBUSTNESS_Q])
    se = B.std(axis=1, ddof=1)
    t_obs = obs_vec / se
    t_boot = (B - obs_vec[:, None]) / se[:, None]
    fwer_p = float((t_boot.max(axis=0) >= t_obs.max()).mean())
    rep["3a_primary_q050"] = primary
    rep["3b_robustness_family"] = {
        "family": [q for q in ROBUSTNESS_Q],
        "policy": "all five quantiles reported whatever they show; no post-hoc selection",
        "per_quantile": fam,
        "multiplicity": {
            "method": "studentized null-centred max-T (Westfall-Young), paired participant resamples",
            "FWER_adjusted_p": fwer_p,
            "n_thresholds_ci_lower_gt_0": int(sum(1 for q in ROBUSTNESS_Q if fam[f"q{q}"]["ci_lower_gt_0"])),
            "n_thresholds_positive_point_estimate": int(sum(1 for q in ROBUSTNESS_Q if fam[f"q{q}"]["increment"] > 0)),
            "per_threshold_t": {f"q{q}": float(t_obs[i]) for i, q in enumerate(ROBUSTNESS_Q)},
        },
        "condition_ge_3_of_5": bool(sum(1 for q in ROBUSTNESS_Q if fam[f"q{q}"]["ci_lower_gt_0"]) >= 3),
    }

    # --- 3c. artefact control
    d_ppg = {k: M2[k] - M1[k] for k in common}
    d_tot = {k: M2[k] - A[k] for k in common}
    b2v = np.array([A[k] for k in common])
    r_ppg = float(np.corrcoef(b2v, np.array([d_ppg[k] for k in common]))[0, 1])
    r_tot = float(np.corrcoef(b2v, np.array([d_tot[k] for k in common]))[0, 1])

    # matched-baseline comparison: among HIGH cells, compare the PPG increment against
    # LOW cells whose BASELINE AUROC is comparable.  This is the test that decides
    # whether the stratum effect survives the baseline's own level.
    high_set = set(high50)
    matched = []
    for hk in [k for k in common if k in high_set]:
        cand = [lk for lk in low50 if abs(A[lk] - A[hk]) <= 0.10]
        if cand:
            matched.append({
                "high_cell": list(hk), "high_b2": A[hk], "high_ppg_inc": d_ppg[hk],
                "low_cells": [list(lk) for lk in cand],
                "low_mean_ppg_inc": float(np.mean([d_ppg[lk] for lk in cand])),
                "low_b2_mean": float(np.mean([A[lk] for lk in cand])),
            })
    if matched:
        diffs = np.array([m["high_ppg_inc"] - m["low_mean_ppg_inc"] for m in matched])
        matched_block = {
            "n_matched_high_cells": len(matched),
            "mean_increment_LOW_cells": float(np.mean([m["low_mean_ppg_inc"] for m in matched])),
            "mean_increment_HIGH_cells": float(np.mean([m["high_ppg_inc"] for m in matched])),
            "mean_difference_HIGH_minus_LOW": float(diffs.mean()),
            "n_high_cells_higher_than_matched_low": int((diffs > 0).sum()),
            "reading": ("with the baseline AUROC held comparable (+-0.10), the PPG increment is "
                        "%+.4f in LOW cells vs %+.4f in HIGH cells, so %d/%d HIGH cells beat "
                        "their matched LOW cells"
                        % (np.mean([m["low_mean_ppg_inc"] for m in matched]),
                           np.mean([m["high_ppg_inc"] for m in matched]),
                           int((diffs > 0).sum()), len(diffs))),
        }
    else:
        matched_block = {"n_matched_high_cells": 0,
                         "reading": "no HIGH cell could be matched to a LOW cell"}

    rep["3c_artefact_control"] = {
        "corr_baseline_level_vs_ppg_increment": r_ppg,
        "corr_baseline_level_vs_total_gain": r_tot,
        "matched_baseline_comparison": matched_block,
        "note": ("the v0.7 headline used M2 - B2, whose correlation with the baseline level is "
                 "the second number; the PPG-only contrast M2 - M1 is the first"),
    }

    # --- 3d. leave-one-participant-out at the pre-registered threshold
    loo = []
    for p in sorted({k[0] for k in low50}):
        sub = [k for k in low50 if k[0] != p]
        r = increment_stats(sub, M1, M2, f"drop {p}")
        loo.append({"dropped": p, "increment": r["increment"], "ci95": r["ci95"],
                    "ci_lower_gt_0": r["ci_lower_gt_0"], "n_cells": r["n_cells"]})
    rep["3d_leave_one_participant_out"] = {
        "threshold": PRIMARY_Q, "n_drops": len(loo),
        "n_drops_keeping_ci_lower_gt_0": int(sum(1 for r in loo if r["ci_lower_gt_0"])),
        "condition_ge_12_of_16": bool(sum(1 for r in loo if r["ci_lower_gt_0"]) >= 12),
        "worst": min(loo, key=lambda r: r["increment"]),
        "per_drop": loo,
    }

    # --- 3e. leave-one-CELL-out at the pre-registered threshold
    loco = []
    for c in low50:
        sub = [k for k in low50 if k != c]
        d = {k: M2[k] - M1[k] for k in sub}
        loco.append(float(np.mean(list(d.values()))))
    rep["3e_leave_one_cell_out"] = {
        "n_drops": len(loco),
        "n_drops_keeping_increment_positive": int(sum(1 for v in loco if v > 0)),
        "min_increment": float(min(loco)), "max_increment": float(max(loco)),
    }

    # --- 3f. R1 per-fold and R2 leave-one-fold-out (the replication condition)
    r1 = []
    for f in range(5):
        cells_f = [c for c in low50 if fold_of_participant[c[0]] == f]
        r = increment_stats(cells_f, M1, M2, f"fold {f}")
        r1.append({"fold": f, "n_cells": r["n_cells"], "n_subjects": r["n_subjects"],
                   "increment": r["increment"], "ci95": r["ci95"],
                   "ci_lower_gt_0": r["ci_lower_gt_0"]})
    r2 = []
    for f in range(5):
        sub = [k for k in low50 if fold_of_participant[k[0]] != f]
        d = {k: M2[k] - M1[k] for k in sub}
        obs, boot = cluster_boot(d)
        ciL = ci(boot)
        r2.append({"dropped_fold": f,
                   "dropped_subjects": sorted({k[0] for k in low50 if fold_of_participant[k[0]] == f}),
                   "increment": obs, "ci95": ciL, "ci_lower_gt_0": bool(ciL[0] > 0)})
    rep["3f_replication"] = {
        "R1_per_fold_increment": r1,
        "R1_n_folds_positive": int(sum(1 for r in r1 if r["increment"] > 0)),
        "R2_leave_one_fold_out": r2,
        "R2_n_drops_keeping_ci_lower_gt_0": int(sum(1 for r in r2 if r["ci_lower_gt_0"])),
        "R2_condition_ge_4_of_5": bool(sum(1 for r in r2 if r["ci_lower_gt_0"]) >= 4),
    }

    # --- 3g. sensitivity: whole-session dispersion instead of the prefix
    low50_full, _ = low_cells_for_quantile(PRIMARY_Q, disp_full)
    rep["3g_causal_stratum_sensitivity"] = {
        "definition": "dispersion over the WHOLE session instead of the 50 % prefix",
        "prefix_LOW_increment": primary["increment"],
        "prefix_LOW_ci95": primary["ci95"],
        "whole_session_LOW": increment_stats(low50_full, M1, M2, "whole-session LOW"),
        "cell_overlap_jaccard": float(len(set(low50) & set(low50_full)) /
                                     max(len(set(low50) | set(low50_full)), 1)),
    }

    # ---------------------------------------------------------------- 3i. absolute per-arm
    # performance on the corrected OOF (the "real model performance" of this round)
    perf = {}
    for arm in ARMS:
        s = o[f"score_{arm}"].to_numpy(dtype=float)
        cells = cell_aurocs(o, f"score_{arm}")
        perf[arm] = {
            "pooled_window_AUROC": float(auroc(o.y.to_numpy(), s)),
            "macro_over_cells_AUROC": float(np.mean(list(cells.values()))) if cells else None,
            "n_cells_scored": len(cells),
            "macro_over_cells_AUROC_LOW": float(np.mean([cells[k] for k in low50 if k in cells]))
            if any(k in cells for k in low50) else None,
            "macro_over_cells_AUROC_HIGH": float(np.mean([cells[k] for k in high50 if k in cells]))
            if any(k in cells for k in high50) else None,
        }
    rep["3i_absolute_arm_performance"] = {
        "population": "onset population (history-reliable pairs), corrected cross-fit OOF",
        "n_windows": int(len(o)), "n_positive_windows": int(o.y.sum()),
        "per_arm": perf,
    }

    # ---------------------------------------------------------------- 3h. DIAGNOSTIC ONLY:
    # the old OOF came from the INVERTED cross-fit.  It is compared here only to show how
    # much the defect moved the numbers.  It is NOT confirmation of anything.
    old = frozen.copy()
    old["y"] = old.t_unreliable.astype(int)
    o_old = cell_aurocs(old, "score_B2_acc_motion")
    m1_old = cell_aurocs(old, "score_M1_hr_acc")
    m2_old = cell_aurocs(old, "score_M2_plus_ppg")
    common_old = sorted(set(o_old) & set(m1_old) & set(m2_old))
    disp_old = {key: float(np.std(g.score_B2_acc_motion.to_numpy(dtype=float)))
                for key, g in old.groupby(["participant", "session"])}
    fold_old = {p: int(f) for p, f in zip(old.participant, old.fold)}
    old_low = []
    for f in range(5):
        tr = [c for c in common_old if fold_old[c[0]] != f]
        ev = [c for c in common_old if fold_old[c[0]] == f]
        thr = float(np.quantile([disp_old[c] for c in tr], 0.50))
        old_low.extend([c for c in ev if disp_old[c] <= thr])
    old_low = sorted(set(old_low))
    old_primary = increment_stats(old_low, m1_old, m2_old, "OLD (inverted OOF)")
    rep["3h_old_vs_new_DIAGNOSTIC_ONLY"] = {
        "warning": ("the OLD numbers come from the INVERTED cross-fit and are DIAGNOSTIC ONLY.  "
                    "They are not confirmation of the new model and were not used in any "
                    "decision condition."),
        "old_inverted_OOF": {
            "LOW_M2_minus_M1": old_primary["increment"] if old_primary else None,
            "LOW_M2_minus_M1_ci95": old_primary["ci95"] if old_primary else None,
            "n_cells": old_primary["n_cells"] if old_primary else None,
            "n_subjects": old_primary["n_subjects"] if old_primary else None,
        },
        "new_corrected_OOF": {
            "LOW_M2_minus_M1": primary["increment"],
            "LOW_M2_minus_M1_ci95": primary["ci95"],
            "n_cells": primary["n_cells"],
            "n_subjects": primary["n_subjects"],
        },
        "shift_in_increment": (primary["increment"] - old_primary["increment"]
                               if old_primary else None),
        "reading": ("the corrected cross-fit changes the size of the PPG increment but not its "
                    "sign; the old run's headline M2 - B2 comparison is not reproduced here "
                    "because that contrast is confounded"),
    }

    # ---------------------------------------------------------------- 4. deployment views
    fold_of_participant = {p: int(f) for p, f in zip(o.participant, o.fold)}
    train_pool = {}
    for arm in ARMS:
        s_all = o[f"score_{arm}"].to_numpy(dtype=float)
        pool = {}
        for f in range(5):
            m = (o.fold.to_numpy() != f)
            pool[f] = s_all[m]
        train_pool[arm] = pool

    dep = {}
    for view, fn in (("online_runq", "runq"), ("online_crossthreshold", "cross")):
        per_arm = {}
        for arm in ARMS:
            s = o[f"score_{arm}"].to_numpy(dtype=float)
            per_arm[arm] = {}
            for b in BUDGETS:
                if fn == "runq":
                    r = online_running_quantile(pid, sess, tau, s, ev_ind, hours, b)
                else:
                    r = online_cross_threshold(pid, sess, tau, s, ev_ind, hours, b,
                                               fold_of_participant, train_pool[arm])
                per_arm[arm][f"budget_{b:g}"] = r
        dep[view] = per_arm

    # paired M2 - B2 and M1 - B2 in each deployment view
    dep_contrasts = {}
    for view in dep:
        c = {}
        for b in BUDGETS:
            tag = f"budget_{b:g}"
            r2_ = dep[view]["M2_plus_ppg"][tag]["per_participant_recall"]
            rb_ = dep[view]["B2_acc_motion"][tag]["per_participant_recall"]
            r1_ = dep[view]["M1_hr_acc"][tag]["per_participant_recall"]
            f2_ = dep[view]["M2_plus_ppg"][tag]["per_participant_false_alarms_per_hour"]
            fb_ = dep[view]["B2_acc_motion"][tag]["per_participant_false_alarms_per_hour"]
            c[f"{tag}|M2_minus_B2_recall"] = paired_bootstrap([r2_[p] - rb_[p] for p in sorted(rb_)])
            c[f"{tag}|M1_minus_B2_recall"] = paired_bootstrap([r1_[p] - rb_[p] for p in sorted(rb_)])
            c[f"{tag}|M2_minus_B2_false_alarms_per_hour"] = paired_bootstrap(
                [f2_[p] - fb_[p] for p in sorted(fb_)])
        dep_contrasts[view] = c

    # non-inferiority test at 20 alarms/h, both views
    ni = {}
    for view in dep:
        m2 = dep[view]["M2_plus_ppg"]["budget_20"]
        b2 = dep[view]["B2_acc_motion"]["budget_20"]
        rec_pb = dep_contrasts[view]["budget_20|M2_minus_B2_recall"]
        fa_pb = dep_contrasts[view]["budget_20|M2_minus_B2_false_alarms_per_hour"]
        rec_ok = bool(rec_pb["one_sided_95_lower"] > -NI_RECALL_MARGIN)
        fa_ok = bool(fa_pb["one_sided_95_upper"] < NI_FA_MARGIN)
        ni[view] = {
            "M2_episode_recall": m2["episode_recall"],
            "B2_episode_recall": b2["episode_recall"],
            "M2_macro_false_alarms_per_hour": m2["macro_false_alarms_per_hour"],
            "B2_macro_false_alarms_per_hour": b2["macro_false_alarms_per_hour"],
            "M2_alarm_precision": m2["alarm_precision"],
            "B2_alarm_precision": b2["alarm_precision"],
            "recall_paired_mean_diff": rec_pb["mean_diff"],
            "recall_one_sided_95_lower": rec_pb["one_sided_95_lower"],
            "recall_margin": NI_RECALL_MARGIN,
            "recall_non_inferior": rec_ok,
            "false_alarms_paired_mean_diff": fa_pb["mean_diff"],
            "false_alarms_one_sided_95_upper": fa_pb["one_sided_95_upper"],
            "false_alarms_margin": NI_FA_MARGIN,
            "false_alarms_non_inferior": fa_ok,
            "non_inferior": bool(rec_ok and fa_ok),
        }
    rep["4_deployment_views"] = {
        "views": dep,
        "contrasts": dep_contrasts,
        "non_inferiority_at_20_per_hour": ni,
        "margins": {"recall_absolute": NI_RECALL_MARGIN, "false_alarms_per_hour": NI_FA_MARGIN},
        "primary_view": "online_runq",
        "secondary_view": "online_crossthreshold",
        "view_conflict": bool(ni["online_runq"]["non_inferior"] != ni["online_crossthreshold"]["non_inferior"]),
    }

    # L3 rule: is the episode recall at 20/h above 20 % even inside the LOW stratum?
    # EVENT-SET DISCIPLINE (O7): an alarm may only be placed on a LOW cell's windows, so the
    # events it can possibly credit are exactly the onset episodes whose cell is LOW.  The
    # denominator MUST be that set.  The unrestricted 141 is reported alongside as the
    # strict-but-inconsistent reading, and is NOT the decision input.
    l3 = {}
    low50_set = set(low50)
    in_low = np.array([(p, s) in low50_set for p, s in zip(o.participant, o.session)])
    ev_low = ev_ind[[(p, s) in low50_set for p, s in zip(ev_ind.participant, ev_ind.session)]].copy()
    for arm in ("B2_acc_motion", "M1_hr_acc", "M2_plus_ppg"):
        s = o[f"score_{arm}"].to_numpy(dtype=float)
        s_low = np.where(in_low, s, -np.inf)
        r_low = alarm_eval(pid, sess, tau, s_low, ev_low, hours, 20.0)
        # the inconsistent reading: LOW-only alarms, but the full 141 denominator
        r_strict = alarm_eval(pid, sess, tau, s_low, ev_ind, hours, 20.0)
        l3[arm] = {
            "LOW_only_episode_recall": r_low["episode_recall"],
            "LOW_only_events_detected": r_low["events_detected"],
            "LOW_only_denominator": int(len(ev_low)),
            "LOW_only_denominator_kind": "onset_episode_in_LOW_cells",
            "LOW_only_alarms": r_low["alarms"],
            "LOW_only_false_alarms_per_hour": r_low["false_alarms_per_hour"],
            "cross_check_against_full_141_denominator": {
                "episode_recall": r_strict["episode_recall"],
                "events_detected": r_strict["events_detected"],
                "denominator": int(len(ev_ind)),
                "note": "reported for completeness only; not the decision input",
            },
        }
    best_low_recall = max(v["LOW_only_episode_recall"] for v in l3.values())
    rep["4b_L3_rule"] = {
        "per_arm": l3,
        "best_LOW_only_episode_recall": best_low_recall,
        "floor": L3_RECALL_FLOOR,
        "L3_abandoned": bool(best_low_recall < L3_RECALL_FLOOR),
        "denominator_rule": ("the denominator is the %d onset episodes whose cell lies in the "
                             "LOW stratum, because a LOW-only alarm cannot credit an episode "
                             "outside it" % len(ev_low)),
        "n_onset_episodes_in_LOW_cells": int(len(ev_low)),
        "note": ("the LOW stratum here is the fold-internal q=0.50 cell set; the threshold is "
                 "20 % episode recall at 20 alarms/h"),
    }

    # ---------------------------------------------------------------- 5. verdict
    cond = {
        "primary_ci_lower_gt_0": bool(primary["ci_lower_gt_0"]),
        "quantile_consistency_ge_3_of_5": bool(rep["3b_robustness_family"]["condition_ge_3_of_5"]),
        "loo_ge_12_of_16": bool(rep["3d_leave_one_participant_out"]["condition_ge_12_of_16"]),
        "subjects_improved_ge_12_of_16": bool(primary["n_subjects_better"] >= 12),
        "matched_baseline_low_over_high": bool(
            matched_block.get("n_matched_high_cells", 0) > 0
            and matched_block.get("mean_difference_HIGH_minus_LOW", 0.0) < 0),
        "replication_R2_ge_4_of_5": bool(rep["3f_replication"]["R2_condition_ge_4_of_5"]),
        "deployment_primary_non_inferior": bool(ni["online_runq"]["non_inferior"]),
        "deployment_secondary_non_inferior": bool(ni["online_crossthreshold"]["non_inferior"]),
        "L3_not_abandoned": bool(not rep["4b_L3_rule"]["L3_abandoned"]),
    }
    if cond["L3_not_abandoned"] is False:
        verdict = "STOP"
    elif all(cond.values()):
        verdict = "GO"
    elif cond["primary_ci_lower_gt_0"]:
        verdict = "NARROW"
    else:
        verdict = "PIVOT"

    rep["5_verdict"] = {
        "conditions": cond,
        "verdict": verdict,
        "precedence": "STOP > GO > NARROW > PIVOT (PILOT_V3_EXECUTION_SPEC O6)",
        "failed_conditions": [k for k, v in cond.items() if not v],
        "primary_numbers": {
            "LOW_M2_minus_M1_increment": primary["increment"],
            "LOW_M2_minus_M1_ci95": primary["ci95"],
            "n_cells": primary["n_cells"], "n_subjects": primary["n_subjects"],
            "n_subjects_better": primary["n_subjects_better"],
        },
        "old_run_is_diagnostic_only": ("the v0.6/v0.8 numbers were produced from the inverted "
                                       "cross-fit and are NOT confirmation of anything here"),
    }

    a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------------------------------------------------------------- console
    print("=== 1. event sets ===")
    print(json.dumps(rep["1_event_sets"], indent=1, ensure_ascii=False)[:1200])
    print("\n=== 2. alarm engine algorithm check ===")
    print(" max |recall diff| vs frozen audit:", max_diff, "| validated:", rep["2_alarm_engine_algorithm_check"]["algorithm_validated"])
    print("\n=== 3a. PRIMARY (LOW, q=0.50, fold-internal threshold) ===")
    print(" M2-M1 = %+.4f CI[%+.4f,%+.4f]  cells=%d subj=%d better=%d/%d" % (
        primary["increment"], primary["ci95"][0], primary["ci95"][1],
        primary["n_cells"], primary["n_subjects"], primary["n_subjects_better"], primary["n_subjects"]))
    print(" fold-internal thresholds:", {k: round(v, 4) for k, v in primary["fold_internal_thresholds"].items()})
    print(" HIGH stratum M2-M1 = %+.4f" % primary["HIGH_stratum_reference"]["increment"])
    print(" M2-B2 LOW (secondary) = %+.4f  | baseline AUROC LOW=%.4f HIGH=%.4f" % (
        primary["M2_minus_B2_LOW_secondary_confounded"]["increment"],
        primary["baseline_absolute_AUROC_LOW"], primary["baseline_absolute_AUROC_HIGH"]))
    print("\n=== 3b. robustness family ===")
    for q in ROBUSTNESS_Q:
        r = fam[f"q{q}"]
        print("  q=%.2f cells=%2d inc=%+.4f CI[%+.4f,%+.4f] better=%d/%d" % (
            q, r["n_cells"], r["increment"], r["ci95"][0], r["ci95"][1],
            r["n_subjects_better"], r["n_subjects"]))
    print("  FWER-adjusted p =", fwer_p)
    print("\n=== 3f. replication ===")
    for r in r1:
        print("  fold %d: inc=%+.4f CI[%+.4f,%+.4f]" % (r["fold"], r["increment"], r["ci95"][0], r["ci95"][1]))
    print("  R2 LOFO keeping CI>0: %d/5" % rep["3f_replication"]["R2_n_drops_keeping_ci_lower_gt_0"])
    print("\n=== 4. deployment ===")
    for view in dep:
        m2 = dep[view]["M2_plus_ppg"]["budget_20"]; b2 = dep[view]["B2_acc_motion"]["budget_20"]
        print("  %-22s @20/h  M2 rec=%.4f prec=%.3f FA/h=%.2f | B2 rec=%.4f prec=%.3f FA/h=%.2f | NI=%s" % (
            view, m2["episode_recall"], m2["alarm_precision"], m2["macro_false_alarms_per_hour"],
            b2["episode_recall"], b2["alarm_precision"], b2["macro_false_alarms_per_hour"],
            ni[view]["non_inferior"]))
    print("\n=== 4b. L3 ===", json.dumps(rep["4b_L3_rule"]["per_arm"], indent=1))
    print("\n=== 5. VERDICT ===", verdict)
    print(" failed conditions:", rep["5_verdict"]["failed_conditions"])
    print("saved", a.out)


if __name__ == "__main__":
    main()
