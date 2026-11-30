#!/usr/bin/env python
"""Stage 14: the online alerting audit - three deployment policies over one OOF table.

The three policies answer the same question ("what does this score buy at a fixed
alarm budget?") under different assumptions, and the manuscript keeps them on
separate axes for that reason:

  controlled     running quantile of each participant's PAST scores, plus a
                 proportional controller that tracks the budget.  Strictly
                 positive lead required.  This is the primary view.
  uncontrolled   the same policy without the controller.  Realised alarms
                 overshoot the budget on bursty arms; recall is not comparable
                 with the controlled view.
  crossthreshold cutoff calibrated on the TRAINING folds only, pooled across
                 participants.  Zero lead included, as in the uncontrolled view.

Everything is computed from the out-of-fold table and the window universe; no
model is fitted here and no label enters a decision.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from hrguard import arms, online
from hrguard.core import sha256_file

POLICIES = ("controlled", "uncontrolled", "crossthreshold")


def audit(oof: pd.DataFrame, events: pd.DataFrame, hours: dict, policy: str,
          budgets=arms.BUDGETS_PER_HOUR, arms_to_score=arms.ARMS) -> dict:
    pid = oof.participant.to_numpy()
    sess = oof.session.to_numpy()
    tau = oof.h_start.to_numpy(dtype=float) + arms.WINDOW_MS
    fold_of = {p: int(f) for p, f in zip(oof.participant, oof.fold)}
    out = {}
    for arm in arms_to_score:
        s = oof[f"score_{arm}"].to_numpy(dtype=float)
        per_budget = {}
        for b in budgets:
            if policy == "controlled":
                r = online.causal_online_alarms(pid, sess, tau, s, events, hours, b,
                                                control=True, strict_lead=True)
            elif policy == "uncontrolled":
                r = online.causal_online_alarms(pid, sess, tau, s, events, hours, b,
                                                control=False, strict_lead=False)
            elif policy == "crossthreshold":
                pool = {f: oof.loc[oof.fold != f, f"score_{arm}"].to_numpy(dtype=float)
                        for f in sorted(set(fold_of.values()))}
                r = online.cross_threshold_alarms(pid, sess, tau, s, events, hours, b,
                                                  fold_of, pool)
            else:
                raise ValueError(f"unknown policy: {policy}")
            per_budget[f"budget_{b:g}"] = r
        out[arm] = per_budget
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oof", required=True, type=Path,
                   help="<prefix>_oof.csv written by stage 13")
    ap.add_argument("--universe", required=True, type=Path,
                   help="endpoint_audit_windows.csv from stage 04")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--policy", default="all", choices=("all",) + POLICIES)
    a = ap.parse_args()

    oof = pd.read_csv(a.oof)
    universe = pd.read_csv(a.universe)
    events = arms.onset_events_from_universe(universe)
    hours = arms.participant_hours(universe)
    if len(events) == 0:
        raise RuntimeError("no onset episodes: check the universe and the lead geometry")

    policies = POLICIES if a.policy == "all" else (a.policy,)
    result = {
        "state": "ONLINE_AUDIT_OK",
        "geometry": {"lead_ms": arms.LEAD_MS, "cooldown_ms": arms.COOLDOWN_MS,
                     "alarm_horizon_ms": arms.ALARM_HORIZON_MS,
                     "warmup_windows": online.WARMUP_WINDOWS},
        "data": {"onset_episodes": int(len(events)),
                 "participants": int(oof.participant.nunique()),
                 "total_participant_hours": round(float(sum(hours.values())), 4),
                 "participant_hours": {k: round(v, 4) for k, v in sorted(hours.items())}},
        "policies": {p: audit(oof, events, hours, p) for p in policies},
        "inputs": {"oof_sha256": sha256_file(a.oof), "universe_sha256": sha256_file(a.universe)},
        "note": ("recall denominators are onset episodes; the controlled view requires a "
                 "strictly positive lead, the other two count zero lead as a hit"),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")

    for p in policies:
        best = max(result["policies"][p][k]["budget_40"]["episode_recall"]
                   for k in result["policies"][p])
        print(f"{p}: onset_episodes={len(events)} best recall@40={best:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
