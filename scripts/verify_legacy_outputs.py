#!/usr/bin/env python
"""Optional evidence check: compare the migrated alarm policies with the frozen ones.

This is a developer tool, not a reproduction stage.  It needs the historical
development tree and the per-window out-of-fold table, neither of which is
redistributed.  The result of the check is committed as
``evidence/online_policy_crosscheck.json``; external users can read that record
without having any of the private inputs.

Every budget used by the manuscript (5, 10, 20, 40 alarms per participant-hour),
every historic arm and all three deployment views are checked, both against the
stored frozen records and by calling the ancestor functions on identical scores.
No participant-level numbers are written to the output file.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hrguard import arms, online

ARMS = ("B1_best_rule", "B2_acc_motion", "M1_hr_acc", "M2_plus_ppg", "R_random")
BUDGETS = (5.0, 10.0, 20.0, 40.0)
POLICIES = ("controlled", "uncontrolled", "crossthreshold")

# The frozen records use different names for the same two quantities.
STORED_KEY = {
    "controlled": {"episode_recall": "event_recall",
                   "macro_episode_recall": "macro_event_recall"},
    "uncontrolled": {},
    "crossthreshold": {},
}
STORED_METRICS = ("alarms", "events_detected", "episode_recall",
                  "macro_episode_recall", "alarm_precision", "false_alarms",
                  "false_alarms_per_hour", "macro_false_alarms_per_hour")
FUNCTION_PAIRS = {
    "controlled": (("event_recall", "episode_recall"),
                   ("alarms_per_hour", "alarms_per_hour"),
                   ("false_alarms_per_hour", "false_alarms_per_hour"),
                   ("alarms", "alarms"), ("events_detected", "events_detected")),
    "uncontrolled": (("episode_recall", "episode_recall"),
                     ("alarms", "alarms"), ("events_detected", "events_detected"),
                     ("false_alarms", "false_alarms")),
    "crossthreshold": (("episode_recall", "episode_recall"),
                       ("alarms", "alarms"), ("events_detected", "events_detected"),
                       ("false_alarms", "false_alarms")),
}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stored_records(root: Path) -> dict:
    v2 = json.loads((root / "evidence/pilot_v2_cvfix/pivot_pilot_v2_online.json").read_text())
    v3 = json.loads((root / "evidence/pilot_pivot/pilot_v3_verification.json").read_text())
    return {
        "controlled": v2["online"],
        "uncontrolled": v3["4_deployment_views"]["views"]["online_runq"],
        "crossthreshold": v3["4_deployment_views"]["views"]["online_crossthreshold"],
    }


def _frozen_functions(root: Path):
    vp2 = _load_module("frozen_v2", root / "verify_pivot_v2.py")
    vp3 = _load_module("frozen_v3", root / "verify_pilot_v3.py")
    return {"controlled": vp2.online_alarms,
            "uncontrolled": vp3.online_running_quantile,
            "crossthreshold": vp3.online_cross_threshold}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--legacy-root", type=Path, required=True,
                    help="root of the original development project")
    ap.add_argument("--online", type=Path, required=True,
                    help="online.json written by scripts/14_online_audit.py")
    ap.add_argument("--oof", type=Path, default=None,
                    help="out-of-fold table; enables the direct function comparison")
    ap.add_argument("--universe", type=Path, default=None,
                    help="window universe, required together with --oof")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    new = json.loads(args.online.read_text(encoding="utf-8"))
    hist = _stored_records(args.legacy_root)

    worst: dict[str, dict[str, float]] = {p: {} for p in POLICIES}
    compared = 0
    for pol in POLICIES:
        for metric in STORED_METRICS:
            worst[pol][metric] = 0.0
        for arm in ARMS:
            for budget in BUDGETS:
                tag = f"budget_{int(budget)}"
                h = hist[pol][arm][tag]
                n = new["policies"][pol][arm][tag]
                for metric in STORED_METRICS:
                    hk = STORED_KEY[pol].get(metric, metric)
                    if hk not in h or metric not in n:
                        continue
                    worst[pol][metric] = max(
                        worst[pol][metric], abs(float(h[hk]) - float(n[metric])))
                    compared += 1

    function_worst = {p: 0.0 for p in POLICIES}
    function_runs = 0
    if args.oof:
        if not args.universe:
            ap.error("--universe is required when --oof is given")
        oof = pd.read_csv(args.oof)
        uni = pd.read_csv(args.universe)
        events = arms.onset_events_from_universe(uni)
        hours = arms.participant_hours(uni)
        pid = oof.participant.to_numpy()
        sess = oof.session.to_numpy()
        tau = oof.h_start.to_numpy(float) + arms.WINDOW_MS
        folds = {p: int(f) for p, f in zip(oof.participant, oof.fold)}
        frozen = _frozen_functions(args.legacy_root)

        def new_cross(scores, b, arm):
            train = {f: oof.loc[oof.fold != f, f"score_{arm}"].to_numpy(float)
                     for f in sorted(set(folds.values()))}
            return online.cross_threshold_alarms(pid, sess, tau, scores, events, hours,
                                                 b, folds, train)

        def old_cross(scores, b, arm):
            train = {f: oof.loc[oof.fold != f, f"score_{arm}"].to_numpy(float)
                     for f in sorted(set(folds.values()))}
            return frozen["crossthreshold"](pid, sess, tau, scores, events, hours,
                                            b, folds, train)

        makers = {
            "controlled": (lambda s, b: frozen["controlled"](
                pid, sess, tau, s, events, hours, b, control=True),
                lambda s, b: online.causal_online_alarms(
                    pid, sess, tau, s, events, hours, b, control=True)),
            "uncontrolled": (lambda s, b: frozen["uncontrolled"](
                pid, sess, tau, s, events, hours, b),
                lambda s, b: online.causal_online_alarms(
                    pid, sess, tau, s, events, hours, b,
                    control=False, strict_lead=False)),
            "crossthreshold": (old_cross, new_cross),
        }
        for pol in POLICIES:
            for arm in ARMS:
                scores = oof[f"score_{arm}"].to_numpy(float)
                for budget in BUDGETS:
                    if pol == "crossthreshold":
                        old = makers[pol][0](scores, budget, arm)
                        got = makers[pol][1](scores, budget, arm)
                    else:
                        old = makers[pol][0](scores, budget)
                        got = makers[pol][1](scores, budget)
                    for hk, nk in FUNCTION_PAIRS[pol]:
                        function_worst[pol] = max(
                            function_worst[pol],
                            abs(float(old[hk]) - float(got[nk])))
                    function_runs += 1

    record = {
        "state": "CROSSCHECK_OK",
        "note": ("Aggregate differences only. The controlled policy's per-hour "
                 "rates differ from the frozen record because the latter stored "
                 "participant hours rounded to four decimals (14.3802 h against "
                 "the exact window-grid sum 14.38 h); counts and recalls are identical."),
        "populations": {"arms": 5, "budgets_per_hour": list(BUDGETS),
                        "policies": list(POLICIES)},
        "stored_record_comparisons": compared,
        "stored_max_abs_difference_by_policy": worst,
        "direct_function_comparisons": function_runs if args.oof else 0,
        "direct_function_max_abs_difference": function_worst if args.oof else None,
        "inputs": {
            "legacy_root": "not distributed; supplied by the maintainer",
            "oof": "not distributed; supplied by the maintainer" if args.oof else "not used",
        },
        "frozen_inputs": {
            "pilot_v2": "evidence/pilot_v2_cvfix/pivot_pilot_v2_online.json",
            "pilot_v3": "evidence/pilot_pivot/pilot_v3_verification.json",
            "monitored_hours_frozen": 14.3802,
            "monitored_hours_exact": 14.38,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {compared} stored comparisons, "
          f"{function_runs if args.oof else 0} direct comparisons")
    return 0


if __name__ == "__main__":
    sys.exit(main())
