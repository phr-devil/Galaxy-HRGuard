"""Independent recomputation + causal online deployment evaluation for the CV-fixed pilot (v2).

Nothing here is fitted.  Everything is re-derived from the frozen universe table and the
out-of-fold score dump produced by `pilot_pivot_reliability_v2.py`:

  * onset episodes are re-derived from the window grid with an independent implementation;
  * fold integrity is re-checked from the OOF table alone;
  * the deployable evaluation is the same causal online protocol used for the v1 audit
    (chronological sweep, per-participant running-quantile threshold on PAST scores only,
    per-participant budget, 10 s cooldown, 10 s alarm horizon) - no labels, no future scores,
    no test-fold score distribution;
  * a hit only counts as an EFFECTIVE detection when it is strictly ahead of the event start
    (lead > 0); lead == 0 hits are reported separately and excluded;
  * contrasts are participant-paired with bootstrap CIs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

STRIDE_MS = 2000
LEAD_MS = 10000
WINDOW_MS = 8000
COOLDOWN_MS = 10000
HORIZON_MS = 10000
WARMUP = 100
BUDGETS = (5.0, 10.0, 20.0, 40.0)
ARMS = ("B1_best_rule", "B2_acc_motion", "M1_hr_acc", "M2_plus_ppg", "R_random")
LOCO = {"running", "jogging", "walking"}
SEED = 20261103


# ---------------------------------------------------------------- episodes (independent)
def episodes(universe: pd.DataFrame) -> pd.DataFrame:
    """Contiguous runs of unreliable windows on the 2 s grid, per (participant, session)."""
    u = universe.sort_values(["participant", "session", "start_ms"]).reset_index(drop=True)
    u["unrel"] = (u.watch_missing.astype(bool) | u.bad10.astype(bool))
    rows, eid = [], 0
    for (p, s), g in u.groupby(["participant", "session"], sort=False):
        cur = None
        prev_t = None
        for r in g.itertuples():
            if r.unrel:
                if cur is None or (r.start_ms - prev_t) > STRIDE_MS + 500:
                    cur = eid
                    eid += 1
                rows.append({"participant": p, "session": s, "episode_id": cur,
                             "start_ms": int(r.start_ms)})
            else:
                cur = None
            prev_t = r.start_ms
    return pd.DataFrame(rows)


def onset_events(universe: pd.DataFrame) -> pd.DataFrame:
    """First window of each unreliable run, keeping only those whose history window is reliable."""
    ep = episodes(universe)
    first = ep.groupby(["participant", "session", "episode_id"], as_index=False).start_ms.min()
    # history window of a target starting at t is the grid window whose start_ms == t - LEAD_MS
    key = {(r.participant, r.session, int(r.start_ms)): i
           for i, r in enumerate(universe.itertuples())}
    keep = []
    for r in first.itertuples():
        j = key.get((r.participant, r.session, int(r.start_ms) - LEAD_MS))
        if j is None:
            continue
        h = universe.iloc[j]
        if bool(h.watch_missing) or bool(h.bad10):
            continue
        keep.append({"participant": r.participant, "session": r.session,
                     "episode_id": int(r.episode_id), "t_start": int(r.start_ms)})
    out = pd.DataFrame(keep)
    return out.sort_values(["participant", "session", "t_start"]).reset_index(drop=True)


# ---------------------------------------------------------------- online policy
def online_alarms(pid, sess, tau, score, events, hours, budget,
                  cooldown=COOLDOWN_MS, horizon=HORIZON_MS, warmup=WARMUP, control=True):
    """Causal online policy.

    Chronological sweep.  At time t the threshold is the running quantile of the participant's
    PAST scores, so no future score, no label and no test-fold distribution is used.  The
    nominal quantile level is budget*hours/n_windows, but the 10 s cooldown collapses bursts of
    high scores, so a purely nominal level realises far fewer alarms than the budget for bursty
    arms (in the v1 audit B2 realised 156 alarms against a 288 target while B1 realised 283 -
    an unfair comparison).  `control=True` closes that gap with a proportional controller that
    only looks at alarms already placed: if fewer alarms have been placed than the budget
    allows for the elapsed time, the threshold level is raised, otherwise lowered.
    """
    order = np.lexsort((np.asarray(tau, dtype=float), np.asarray(sess, dtype=object),
                        np.asarray(pid, dtype=object)))
    present = set(np.asarray(pid).tolist())
    hours = {p: h for p, h in hours.items() if p in present}
    k_budget = {p: int(round(budget * h)) for p, h in hours.items()}
    n_win = pd.Series(np.asarray(pid)).value_counts().to_dict()
    frac = {p: min(0.5, budget * hours[p] / max(n_win.get(p, 0), 1)) for p in hours}
    ev_pid = events.participant.to_numpy()
    ev_sess = events.session.to_numpy()
    ev_t = events.t_start.to_numpy(dtype=float)
    ev_key = list(zip(events.participant, events.session, events.episode_id))
    used, last, hist, det, det_strict, leads, n_fa, n_al, n_zero = {}, {}, {}, set(), set(), [], 0, 0, 0
    t0, seen, ctrl_update = {}, {}, 50
    for i in order:
        p, s, t = pid[i], sess[i], float(tau[i])
        v = score[i]
        if np.isnan(v):
            continue
        t0.setdefault(p, t)
        h = hist.setdefault(p, [])
        fire = False
        if len(h) >= warmup:
            thr = float(np.percentile(h, 100.0 * (1.0 - frac[p])))
            fire = v >= thr
        h.append(v)
        seen[p] = seen.get(p, 0) + 1
        if control and seen[p] % ctrl_update == 0:
            target = budget * (t - t0[p]) / 3.6e6
            ratio = (used.get(p, 0) + 0.5) / (target + 0.5)
            frac[p] = float(np.clip(frac[p] / max(ratio, 0.2) ** 0.7, 1e-5, 0.5))
        if not fire or used.get(p, 0) >= k_budget.get(p, 0):
            continue
        prev = last.get((p, s))
        if prev is not None and (t - prev) < cooldown:
            continue
        used[p] = used.get(p, 0) + 1
        last[(p, s)] = t
        n_al += 1
        m = (ev_pid == p) & (ev_sess == s) & (ev_t >= t) & (ev_t <= t + horizon)
        if m.any():
            j = int(np.flatnonzero(m)[np.argmin(ev_t[m])])
            lead = float(ev_t[j] - t)
            leads.append(lead)
            det.add(ev_key[j])
            if lead > 0:                      # strictly ahead of the failure
                det_strict.add(ev_key[j])
            else:
                n_zero += 1
        else:
            n_fa += 1
    per_rec, per_fa = {}, {}
    for p, g in events.groupby("participant"):
        tot = len(g)
        per_rec[p] = float(sum(1 for r in g.itertuples()
                               if (r.participant, r.session, int(r.episode_id)) in det_strict) / tot)
    for p, hh in hours.items():
        tp = sum(1 for k in det_strict if k[0] == p)
        per_fa[p] = float((used.get(p, 0) - tp) / max(hh, 1e-9))
    n_strict = len(det_strict)
    return {
        "policy": ("chronological; threshold = running quantile of the participant's past scores; "
                   "per-participant budget; 10 s cooldown; 10 s horizon"),
        "alarms": int(n_al),
        "alarms_per_hour": float(n_al / max(sum(hours.values()), 1e-9)),
        "budget_target_alarms": int(sum(k_budget.values())),
        "events_detected": int(n_strict),
        "event_recall": float(n_strict / max(len(events), 1)),
        "macro_event_recall": float(np.mean(list(per_rec.values()))) if per_rec else None,
        "alarm_precision": float(n_strict / max(n_al, 1)),
        "false_alarms_per_hour": float(n_fa / max(sum(hours.values()), 1e-9)),
        "macro_false_alarms_per_hour": float(np.mean(list(per_fa.values()))),
        "hits_with_zero_lead_excluded": int(n_zero),
        "detections_including_zero_lead": int(len(det)),
        "median_lead_ms": float(np.median(leads)) if leads else None,
        "lead_histogram_ms": {"<=0": int(sum(1 for x in leads if x <= 0)),
                              "2000": int(sum(1 for x in leads if 0 < x <= 2000)),
                              "4000": int(sum(1 for x in leads if 2000 < x <= 4000)),
                              "6000": int(sum(1 for x in leads if 4000 < x <= 6000)),
                              ">6000": int(sum(1 for x in leads if x > 6000))},
        "per_participant_recall": {k: v for k, v in sorted(per_rec.items())},
        "per_participant_false_alarms_per_hour": {k: v for k, v in sorted(per_fa.items())},
    }


# ---------------------------------------------------------------- ranking (causal within session)
def prefix_centred(score, keys):
    out = np.empty_like(np.asarray(score, dtype=float))
    df = pd.DataFrame({"k": keys, "v": np.asarray(score, dtype=float), "i": np.arange(len(score))})
    for _, g in df.groupby("k", sort=False):
        v = g.v.to_numpy(dtype=float)
        prev = np.concatenate([[np.nan], np.cumsum(v)[:-1]]) / np.maximum(np.arange(len(v)), 1)
        out[g.i.to_numpy()] = np.nan_to_num(v - prev, nan=0.0)
    return out


def paired(diffs, n_boot=10000, seed=SEED, higher_is_better=True):
    d = np.asarray([x for x in diffs if x is not None], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(d, zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
    except Exception:
        p = None
    good = d[d > 0] if higher_is_better else d[d < 0]
    tot = float(np.abs(d[d != 0]).sum())
    sign = 1.0 if higher_is_better else -1.0
    top3 = float(np.abs(np.sort(sign * d)[::-1][:3].sum()) / tot) if tot else 0.0
    return {"n": int(len(d)), "mean_diff": float(d.mean()),
            "median_diff": float(np.median(d)), "ci95_mean_diff": [float(lo), float(hi)],
            "p_wilcoxon": p,
            "n_second_better": int((sign * d > 0).sum()), "n_second_worse": int((sign * d < 0).sum()),
            "n_tied": int((d == 0).sum()), "top3_share_of_gain": top3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", required=True)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    uni = pd.read_csv(a.universe)
    o = pd.read_csv(a.oof)
    res = json.loads(Path(a.result).read_text(encoding="utf-8"))

    ev = onset_events(uni)
    hours = res["data"]["participant_hours"]
    rep = {"onset_episodes_recomputed": int(len(ev)),
           "onset_episodes_recorded": int(res["data"]["onset_episodes"]),
           "episode_count_matches": int(len(ev)) == int(res["data"]["onset_episodes"])}

    # ---- independent fold integrity from the OOF table alone
    fold_of = o.groupby("participant").fold.nunique()
    fold_sizes = o.groupby("fold").participant.nunique().to_dict()
    rep["fold_integrity"] = {
        "participants_in_exactly_one_fold": bool((fold_of == 1).all()),
        "n_participants": int(o.participant.nunique()),
        "subjects_per_fold": {str(k): int(v) for k, v in sorted(fold_sizes.items())},
        "rows_scored": int(len(o)),
        "rows_with_any_nan_score": int(o[[f"score_{x}" for x in ARMS]].isna().any(axis=1).sum()),
        "per_fold_rows": {str(k): int(v) for k, v in o.groupby("fold").size().items()},
    }

    pid = o.participant.to_numpy()
    sess = o.session.to_numpy()
    tau = o.h_start.to_numpy(dtype=float) + WINDOW_MS
    y = o.t_unreliable.to_numpy(dtype=int)
    keys = [f"{p}|{s}" for p, s in zip(pid, sess)]

    # ---- ranking
    rank = {}
    for arm in ARMS:
        s = o[f"score_{arm}"].to_numpy(dtype=float)
        pc = prefix_centred(s, keys)
        rank[arm] = {"pooled_AUROC": float(roc_auc_score(y, s)),
                     "pooled_AUPRC": float(average_precision_score(y, s)),
                     "prefix_centred_AUROC_causal": float(roc_auc_score(y, pc))}
    rep["ranking"] = rank

    # ---- online deployment
    online = {}
    for arm in ARMS:
        s = o[f"score_{arm}"].to_numpy(dtype=float)
        online[arm] = {f"budget_{b:g}": online_alarms(pid, sess, tau, s, ev, hours, b)
                       for b in BUDGETS}
    rep["online"] = online

    # ---- paired contrasts
    contrasts = {}
    for first, second in (("B2_acc_motion", "M1_hr_acc"), ("B2_acc_motion", "M2_plus_ppg"),
                          ("M1_hr_acc", "M2_plus_ppg")):
        key = f"{second}_minus_{first}"
        c = {}
        for b in BUDGETS:
            tag = f"budget_{b:g}"
            r1 = online[first][tag]["per_participant_recall"]
            r2 = online[second][tag]["per_participant_recall"]
            c[f"{tag}_recall"] = paired([r2[p] - r1[p] for p in sorted(r1)])
            f1 = online[first][tag]["per_participant_false_alarms_per_hour"]
            f2 = online[second][tag]["per_participant_false_alarms_per_hour"]
            c[f"{tag}_false_alarm_rate"] = paired([f2[p] - f1[p] for p in sorted(f1)],
                                                  higher_is_better=False)
        pc1 = _per_participant_auroc(y, o[f"score_{first}"].to_numpy(float), pid, keys)
        pc2 = _per_participant_auroc(y, o[f"score_{second}"].to_numpy(float), pid, keys)
        c["prefix_centred_AUROC"] = paired(
            [pc2[p] - pc1[p] for p in sorted(pc1) if pc1[p] is not None and pc2[p] is not None])
        contrasts[key] = c
    rep["contrasts"] = contrasts

    # ---- robustness
    ev_big = ev.groupby("participant").apply(
        lambda g: g.assign(n=1).n.sum(), include_groups=False)
    n_by_ep = episodes(uni).groupby(["participant", "session", "episode_id"]).size().rename("n")
    ev = ev.merge(n_by_ep.reset_index(), on=["participant", "session", "episode_id"], how="left")
    drop = ev.sort_values("n", ascending=False).groupby("participant").head(1)
    ev_kept = ev[~ev.set_index(["participant", "session", "episode_id"]).index.isin(
        drop.set_index(["participant", "session", "episode_id"]).index)].reset_index(drop=True)
    top3 = ev.groupby("participant").size().sort_values(ascending=False).head(3).index.tolist()
    ev_top3 = ev[~ev.participant.isin(top3)].reset_index(drop=True)
    hours_top3 = {p: h for p, h in hours.items() if p not in top3}
    rob = {"dropped_largest_episodes": int(len(drop)), "episodes_after_drop": int(len(ev_kept)),
           "top3_participants": top3,
           "top3_episode_share": float(ev.participant.isin(top3).sum() / len(ev)),
           "leave_largest_out": {}, "drop_top3": {}}
    for arm in ("B2_acc_motion", "M1_hr_acc", "M2_plus_ppg"):
        s = o[f"score_{arm}"].to_numpy(dtype=float)
        rob["leave_largest_out"][arm] = {
            f"budget_{b:g}": online_alarms(pid, sess, tau, s, ev_kept, hours, b)["event_recall"]
            for b in (10.0, 20.0, 40.0)}
        m = np.array([p not in top3 for p in pid])
        rob["drop_top3"][arm] = {
            f"budget_{b:g}": online_alarms(pid[m], sess[m], tau[m], s[m], ev_top3, hours_top3, b)[
                "macro_event_recall"] for b in (10.0, 20.0, 40.0)}
    rep["robustness"] = rob

    # ---- locomotor / non-locomotor (own budget and hours each)
    strata = {}
    for name, inloco in (("locomotor", True), ("nonlocomotor", False)):
        m = np.array([(x in LOCO) == inloco for x in sess])
        ev_s = ev[np.array([(x in LOCO) == inloco for x in ev.session])].reset_index(drop=True)
        # hours are apportioned by SESSION share (a locomotor session contributes far fewer
        # analysable windows, so a window-share split would understate its recording time),
        # and warmup is shortened because a stratum holds far fewer windows per participant
        h_s = _hours(uni, inloco, hours)
        # locomotor sessions hold ~49 windows per participant, too few for a 100-window warmup,
        # so that stratum uses a short warmup and is reported as low-power
        wu = 20 if inloco else WARMUP
        block = {"windows": int(m.sum()), "onset_positives": int(y[m].sum()),
                 "onset_episodes": int(len(ev_s)), "hours": round(float(sum(h_s.values())), 3),
                 "warmup_used": wu,
                 "low_power": bool(inloco and len(ev_s) < 40), "arms": {}}
        for arm in ARMS:
            s = o[f"score_{arm}"].to_numpy(dtype=float)
            block["arms"][arm] = {
                "AUROC": float(roc_auc_score(y[m], s[m])) if 0 < y[m].sum() < m.sum() else None,
                **{f"budget_{b:g}": online_alarms(pid[m], sess[m], tau[m], s[m], ev_s, h_s, b,
                                                  warmup=wu)
                   for b in (10.0, 20.0)}}
        strata[name] = block
    rep["strata"] = strata

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"episodes": rep["onset_episodes_recomputed"],
                      "matches": rep["episode_count_matches"],
                      "fold_ok": rep["fold_integrity"]["participants_in_exactly_one_fold"],
                      "recall@20": {k: round(v["budget_20"]["event_recall"], 3)
                                    for k, v in online.items()},
                      "alarms@20": {k: v["budget_20"]["alarms"] for k, v in online.items()}},
                     indent=1))


def _per_participant_auroc(y, s, pid, keys):
    out = {}
    pc = prefix_centred(s, keys)
    for p in sorted(set(pid)):
        m = np.asarray(pid) == p
        if 3 <= y[m].sum() <= m.sum() - 3:
            out[p] = float(roc_auc_score(y[m], pc[m]))
        else:
            out[p] = None
    return out


def _hours(uni, inloco, total_hours):
    """Per-participant recorded hours restricted to locomotor / non-locomotor sessions.

    The pilot's `participant_hours` covers every session, so each stratum receives the share
    corresponding to the number of sessions it contains.
    """
    sel = uni.session.isin(LOCO) if inloco else ~uni.session.isin(LOCO)
    n_in = uni[sel].groupby("participant").session.nunique()
    n_all = uni.groupby("participant").session.nunique()
    return {p: float(total_hours.get(p, 0.0)) * float(n_in.get(p, 0)) / max(int(n_all.get(p, 1)), 1)
            for p in total_hours}


if __name__ == "__main__":
    main()
