#!/usr/bin/env python
"""Stage 13: the five-arm ranking pilot - cross-fitted out-of-fold scores.

Development cohort only.  Fits the frozen learner once per fold per arm, writes
the out-of-fold table and an aggregate summary.  Nothing is tuned: the folds, the
features, the learner and its settings are fixed in `hrguard.arms`.

The out-of-fold table is participant level and must not be published; keep it
under `outputs/` (git-ignored) and publish only the summary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hrguard import arms, stats
from hrguard.core import sha256_file


def summarise(fit: dict) -> dict:
    oof = fit["oof"]
    y = oof.t_unreliable.to_numpy(dtype=int)
    groups = oof.participant.to_numpy()
    out = {}
    for arm in arms.ARMS:
        s = oof[f"score_{arm}"].to_numpy(dtype=float)
        macro = stats.subject_macro_auprc(y, s, groups)
        ci = stats.cluster_bootstrap_auroc(y, s, groups)
        out[arm] = {
            "auroc": stats.auroc(y, s),
            "auroc_ci_lower": ci["ci_lower"],
            "auroc_ci_upper": ci["ci_upper"],
            "auprc": stats.average_precision(y, s),
            "subject_macro_auprc": macro["macro"],
            "subjects_scored": macro["n_scored"],
            "prevalence": float(y.mean()),
            "ci_method": f"participant-cluster bootstrap, {ci['n_boot']} reps, seed {ci['seed']}",
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True, type=Path,
                    help="pivot_features.csv from stage 05 (development participants only)")
    ap.add_argument("--universe", required=True, type=Path,
                    help="endpoint_audit_windows.csv from stage 04")
    ap.add_argument("--out", required=True, type=Path,
                    help="summary JSON; the OOF table is written beside it as <out>_oof.csv")
    a = ap.parse_args()

    features = pd.read_csv(a.features)
    universe = pd.read_csv(a.universe)
    fit = arms.cross_fit(features, universe)

    oof_path = a.out.with_name(a.out.stem + "_oof.csv")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fit["oof"].to_csv(oof_path, index=False)

    summary = {
        "state": "CROSS_FIT_OOF_WRITTEN",
        "protocol": "Galaxy-HRGuard five-arm ranking pilot",
        "seed": arms.PILOT_SEED,
        "learner": arms.LEARNER,
        "geometry": {"window_ms": arms.WINDOW_MS, "stride_ms": arms.STRIDE_MS,
                     "lead_ms": arms.LEAD_MS, "cooldown_ms": arms.COOLDOWN_MS,
                     "alarm_horizon_ms": arms.ALARM_HORIZON_MS},
        "arm_columns": {"M1_hr_acc": list(arms.M1_COLS), "M2_plus_ppg": list(arms.M2_COLS)},
        "data": fit["data"],
        "folds": fit["folds"],
        "b1_rules": fit["b1_rules"],
        "coefficients": fit["coefficients"],
        "arms": summarise(fit),
        "oof_rows": int(len(fit["oof"])),
        "oof_sha256": sha256_file(oof_path),
        "inputs": {"features_sha256": sha256_file(a.features),
                   "universe_sha256": sha256_file(a.universe)},
        "publishable": {"oof_rows": False, "note": "participant-level rows stay local; only this summary may be published"},
    }
    a.out.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"state": summary["state"], "oof": str(oof_path),
                      "onset_rows": summary["data"]["onset_population_rows"],
                      "onset_episodes": summary["data"]["onset_episodes"],
                      "auroc": {k: round(v["auroc"], 4) for k, v in summary["arms"].items()}},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
