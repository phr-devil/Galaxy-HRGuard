"""Fair, same-protocol comparison: can a rule do what the learned model does?

Motivation
----------
Two results currently sit in tension:

  (a) the pilot's ALARM view: M2 (learned) reaches only 18.4% episode recall
      at 20 alarms/h, and at 5 alarms/h it is WORSE than the ACC rule
      (3.5% vs 7.8%);
  (b) the zero-fit episode audit: the simple rule "trail8 < 1.0" (the watch's
      own HR was already partially degraded in the last 8 s) detects 46.8% of
      onset episodes within activity, with a median lead of 12 s.

These are not comparable as reported: (b) is a free-running rule evaluated on
the FULL population with no alarm budget, (a) is a budgeted protocol with a
10 s cooldown on the ONSET population only.  Either could be an artifact of
the evaluation protocol rather than of the method.

This script re-evaluates every arm under ONE protocol, on the ONSET population,
with the same budget/cooldown/horizon machinery, and additionally reports the
free-running rule view on the same onset population.  A method is only
interesting if it wins in BOTH views.

Arms
----
  R0  ACC motion >= 3.0            (rule)
  R1  trail8 < 1.0                 (rule; watch's own partial degradation)
  R2  trail30 <= 0.75              (rule; longer degradation window)
  R3  motion + trail8 (fixed sum)  (rule combination, no fitting)
  M1  ACC + HR-state (learned, OOF)
  M2  ACC + HR-state + PPG (learned, OOF)

Protocol
--------
  population : onset population from the saved OOF (history reliable)
  alarms     : greedy by descending score, per-participant cooldown 10 s,
               budget b alarms per participant-hour, alarm at tau = h_start+8 s
  detection  : an onset episode is detected if its t_start lies in
               [tau, tau+10 s]; lead = t_start - tau
  episode    : the pilot's episode_id grouping (same as the pilot's evaluation)
  additionally: free-running rule recall on the same onset population
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hrguard import SEAL, sha256_file

COOLDOWN_MS = 10000
ALARM_HORIZON_MS = 10000
TAU_OFFSET_MS = 8000
BUDGETS = (5.0, 10.0, 20.0, 40.0)


def sanitize(s):
    s = np.asarray(s, dtype=float)
    return np.where(np.isfinite(s), s, -1e9)


def evaluate_alarms(df, score, onset_events, hours, budgets):
    """Identical machinery to the pilot (evaluate_alarms)."""
    score = sanitize(score)
    pid_arr = df.participant.to_numpy()
    tau_arr = df.h_start.to_numpy(dtype=float) + TAU_OFFSET_MS
    ev_pid = onset_events.participant.to_numpy()
    ev_key = list(zip(onset_events.participant, onset_events.session,
                      onset_events.episode_id))
    ev_t = onset_events.t_start.to_numpy(dtype=float)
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
        per_rec = {}
        for p, g in onset_events.groupby("participant"):
            per_rec[p] = float(sum(1 for r in g.itertuples()
                                   if (r.participant, r.session, int(r.episode_id)) in det) / len(g))
        per_fa = {}
        for p, h in hours.items():
            tp_p = sum(1 for k in det if k[0] == p)
            per_fa[p] = float((used.get(p, 0) - tp_p) / max(h, 1e-9))
        out[f"budget_{b:g}"] = {
            "alarms": int(n_alarms), "onset_events": int(len(onset_events)),
            "events_detected": int(len(det)),
            "event_recall": float(len(det) / max(len(onset_events), 1)),
            "macro_event_recall": float(np.mean(list(per_rec.values()))) if per_rec else None,
            "false_alarms": int(n_fa),
            "macro_false_alarms_per_hour": float(np.mean(list(per_fa.values()))),
            "median_lead_ms": float(np.median(tp_lead)) if tp_lead else None,
            "n_lead_ge_8s": int(sum(1 for x in tp_lead if x >= 8000)),
            "per_participant_recall": per_rec,
        }
    return out


def free_running_rule(df, flag, onset_events):
    """Rule fires whenever the flag is true; episode detected if any flagged
    window's tau falls in [t_start-8s, t_start+2s] (the same 10 s window the
    budgeted protocol uses, without any budget)."""
    df = df.copy()
    df["_tau"] = df.h_start.astype(float) + TAU_OFFSET_MS
    fl = np.asarray(flag, dtype=float) > 0.5
    f = df[fl]
    ev = onset_events
    det = set()
    leads = []
    for r in ev.itertuples():
        lo, hi = r.t_start - TAU_OFFSET_MS, r.t_start + 2000
        hit = f[(f.participant == r.participant) & (f.session == r.session)
                & (f._tau >= lo) & (f._tau <= hi)]
        if len(hit):
            det.add((r.participant, r.session, int(r.episode_id)))
            leads.append(float(r.t_start - hit._tau.min()))
    per_rec = {}
    for p, g in ev.groupby("participant"):
        per_rec[p] = float(sum(1 for r in g.itertuples()
                               if (r.participant, r.session, int(r.episode_id)) in det) / len(g))
    burden = float(fl.mean())
    return {"episodes_detected": len(det), "n_episodes": len(ev),
            "episode_recall": float(len(det) / max(len(ev), 1)),
            "macro_episode_recall": float(np.mean(list(per_rec.values()))) if per_rec else None,
            "flag_rate": burden,
            "median_lead_s": float(np.median(leads)) / 1000 if leads else None,
            "per_participant_recall": per_rec}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oof", required=True, type=Path)
    ap.add_argument("--result", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    df = pd.read_csv(args.oof)
    rec = json.loads(args.result.read_text(encoding="utf-8"))
    df["y"] = df.t_unreliable.astype(int)

    hours = rec["data"]["participant_hours"]
    onset_events = df[df.y == 1][["participant", "session", "episode_id", "t_start"]].copy()

    # rule scores (all training-free, functions of the HISTORY window only)
    df["s_rule_acc3"] = (df.score_B2_acc_motion >= 3.0).astype(float)
    df["s_rule_trail8"] = (df.h_n_watch_valid < 8).astype(float)
    df["s_rule_trail30"] = (df.h_valid_fraction <= 0.75).astype(float)
    df["s_rule_motion_plus_trail8"] = (df.score_B2_acc_motion / 3.0
                                        + (df.h_n_watch_valid < 8).astype(float))

    ARMS = {
        "R0_rule_acc_ge3": "s_rule_acc3",
        "R1_rule_trail8_degraded": "s_rule_trail8",
        "R2_rule_trail30_degraded": "s_rule_trail30",
        "R3_rule_motion_plus_trail8": "s_rule_motion_plus_trail8",
        "M1_learned_acc_hr": "score_M1_hr_acc",
        "M2_learned_acc_hr_ppg": "score_M2_plus_ppg",
    }

    out = {"state": "PIVOT_SAME_PROTOCOL_RULE_VS_MODEL",
           "oof_sha256": sha256_file(args.oof), "sealed_UNREAD": sorted(SEAL),
           "protocol": {"population": "onset population (history reliable)",
                        "cooldown_ms": COOLDOWN_MS, "alarm_horizon_ms": ALARM_HORIZON_MS,
                        "tau": "h_start + 8000 ms", "budgets_alarms_per_hour": list(BUDGETS),
                        "onset_events": int(len(onset_events))},
           "budgeted": {}, "free_running_rules": {}}

    print("=== SAME-PROTOCOL BUDGETED ALARMS (onset population) ===")
    for name, col in ARMS.items():
        r = evaluate_alarms(df, df[col].to_numpy(), onset_events, hours, BUDGETS)
        out["budgeted"][name] = r
        print("  %-26s" % name, " | ".join(
            "%s rec=%.3f FA/h=%.1f lead>=8s=%d" % (b.replace("budget_", ""),
                                                   v["event_recall"],
                                                   v["macro_false_alarms_per_hour"],
                                                   v["n_lead_ge_8s"])
            for b, v in r.items()))

    print("\n=== FREE-RUNNING RULES (same onset population, no budget) ===")
    for name, col in ARMS.items():
        if not name.startswith("R"):
            continue
        r = free_running_rule(df, df[col].to_numpy(), onset_events)
        out["free_running_rules"][name] = r
        print("  %-26s episode_recall=%.3f macro=%.3f flag_rate=%.4f median_lead_s=%s" % (
            name, r["episode_recall"], r["macro_episode_recall"], r["flag_rate"],
            r["median_lead_s"]))

    # per-participant recall of the best arms, to expose concentration
    print("\n=== PER-PARTICIPANT EPISODE RECALL (budget 20/h) ===")
    for name in ("R1_rule_trail8_degraded", "M2_learned_acc_hr_ppg"):
        pr = out["budgeted"][name]["budget_20"]["per_participant_recall"]
        vals = list(pr.values())
        print("  %-26s mean=%.3f  min=%.3f  n_zero=%d  top3_share=%.3f" % (
            name, float(np.mean(vals)), float(np.min(vals)),
            int(sum(v == 0 for v in vals)),
            float(sum(sorted(vals)[-3:]) / max(sum(vals), 1e-9))))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
