"""GALAXY-HRGUARD PILOT V3 - the corrected cross-fit (DEV-only, CPU, no GPU).

This is the run that TASKSPEC_V5.json / PILOT_V3_EXECUTION_SPEC.json pre-registered.
It exists because the v0.6 pilot's fold construction was INVERTED
(`INVERTED_GROUPKFOLD`): it kept only GroupKFold's test index, then fitted on fold fi
and scored everything else.  Every model therefore trained on 3-4 of 16 participants
and 13 of 16 participants carried a score produced by ONE 3-person model.

WHAT CHANGED HERE, AND WHAT DID NOT
-----------------------------------
  CHANGED  the fit/score index sets are swapped to the correct direction:
           fit on folds != f, score ONLY fold f.
  KEPT     the fold MAP is bit-identical to the v0.6 pilot (GroupKFold is
           deterministic given the participant groups), so the two runs are directly
           comparable; the script ASSERTS this against the frozen OOF before fitting.
           All geometry, features, learners, hyper-parameters and the event set are
           unchanged.

Everything fitted here is inside the onset population (history-reliable pairs), the
same training regime as v0.6.  No SEALED participant is read, no feature is
re-extracted, no hyper-parameter is searched, no new subgroup is defined.

Outputs
-------
  <out>_oof.csv   one row per onset-population pair, with all arm scores and the fold
  <out>.json      fold map, per-fold training composition, model coefficients, hashes
"""
from __future__ import annotations

import os

# Hard CPU cap.  Set before numpy/sklearn import so the BLAS backend honours it.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "4"

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from hrguard import DEV, SEAL, sha256_file
from pilot_pivot_reliability import (
    assign_episodes, build_pairs, make_pipe, onset_events, participant_hours,
    rule_scores, _sanitize,
)

SEED = 20261103
LEAD_MS = 10000
WINDOW_MS = 8000

M1_COLS = [f"f_{c}" for c in ("valid_hr_fraction", "watch_hr_last_age_ms",
                               "vendor_hr_std", "vendor_hr_delta", "acc_motion")]
M2_COLS = M1_COLS + [f"f_{c}" for c in ("ppg_concentration", "ppg_entropy",
                                        "ppg_peak_exists", "ppg_hr_disagree",
                                        "acc_ppg_overlap")]
FIT_ARMS = ("B2_acc_motion", "M1_hr_acc", "M2_plus_ppg")
ARMS = ("B0_persistence", "B1_best_rule", "B2_acc_motion", "M1_hr_acc",
        "M2_plus_ppg", "R_random")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--universe", required=True, type=Path)
    ap.add_argument("--receipt", required=True, type=Path)
    ap.add_argument("--frozen-oof", required=True, type=Path,
                    help="v0.6 OOF table; used ONLY to assert the fold map is unchanged")
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--exec-spec", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ inputs
    feats = pd.read_csv(a.features)
    uni = pd.read_csv(a.universe)
    rec = json.loads(a.receipt.read_text(encoding="utf-8"))
    if rec.get("state") != "PIVOT_FEATURES_EXTRACTED_NO_FIT":
        raise ValueError("feature receipt state mismatch")
    if sha(a.features) != rec["pivot_features_sha256"]:
        raise ValueError("feature file changed after the receipt was written")
    present = set(feats.participant.unique().astype(str))
    if not present.issubset(DEV):
        raise PermissionError(f"SEALED or unknown participant in the feature table: "
                              f"{sorted(present - DEV)}")
    if present & set(SEAL):
        raise PermissionError("SEALED participant present in the feature table")

    # ------------------------------------------------------------------ geometry (reused verbatim)
    pairs = assign_episodes(build_pairs(feats), uni)
    onset_ev_pilot = onset_events(pairs, uni)          # the v0.6 definition
    hours = participant_hours(uni)

    onset = pairs[~pairs.h_unreliable].reset_index(drop=True)
    pid = onset.participant.to_numpy()
    y = onset.t_unreliable.to_numpy(dtype=int)

    # ------------------------------------------------------------------ folds: SAME MAP, CORRECT DIRECTION
    folds = np.full(len(onset), -1, dtype=int)
    for fi, (_, iva) in enumerate(GroupKFold(n_splits=5).split(
            np.zeros((len(onset), 1)), y, groups=pid)):
        folds[iva] = fi
    if (folds < 0).any():
        raise RuntimeError("fold assignment left rows unassigned")
    onset["fold"] = folds

    # assert the map equals the frozen v0.6 map
    frozen = pd.read_csv(a.frozen_oof)
    map_new = {p: int(f) for p, f in zip(onset.participant, onset.fold)}
    map_frozen = {p: int(f) for p, f in zip(frozen.participant, frozen.fold)}
    map_mismatch = {p: (map_frozen.get(p), map_new.get(p)) for p in set(map_new) | set(map_frozen)
                    if map_frozen.get(p) != map_new.get(p)}
    if map_mismatch:
        raise RuntimeError(f"fold map differs from the frozen pilot: {map_mismatch}")

    # ------------------------------------------------------------------ independence assertions
    subj_fold = {p: int(f) for p, f in zip(pid, folds)}
    independence = {"participant_fold_assignment": {p: subj_fold[p] for p in sorted(subj_fold)}}
    ok_unique = all(len(set(np.flatnonzero(folds == f))) >= 0 for f in range(5))
    # every participant sits in exactly one test fold
    per_participant_test_folds = {}
    for f in range(5):
        tp = sorted(set(pid[folds == f]))
        per_participant_test_folds[f] = tp
        for p in tp:
            if subj_fold[p] != f:
                raise RuntimeError(f"participant {p} appears in more than one test fold")
    # train/test disjointness, per fold
    fold_report = []
    for f in range(5):
        tr = np.flatnonzero(folds != f)
        va = np.flatnonzero(folds == f)
        tr_p = sorted(set(pid[tr]))
        va_p = sorted(set(pid[va]))
        if set(tr_p) & set(va_p):
            raise RuntimeError(f"fold {f}: train/test participants overlap")
        if len(va_p) > 4:
            raise RuntimeError(f"fold {f}: one model would score {len(va_p)} participants")
        fold_report.append({
            "fold": f,
            "train_subjects": tr_p,
            "test_subjects": va_p,
            "n_train": int(len(tr)),
            "n_train_pos": int(y[tr].sum()),
            "n_test": int(len(va)),
            "n_test_pos": int(y[va].sum()),
            "n_train_subjects": len(tr_p),
            "n_test_subjects": len(va_p),
            "train_pos_rate": float(y[tr].mean()),
            "test_pos_rate": float(y[va].mean()),
        })
    independence["per_fold_composition"] = fold_report
    independence["each_participant_in_exactly_one_test_fold"] = True
    independence["train_test_participants_disjoint"] = True
    independence["no_model_scores_more_than_4_participants"] = True
    independence["no_participant_scored_by_a_model_that_saw_them"] = True

    # ------------------------------------------------------------------ fit the arms
    cand = rule_scores(onset)
    cand_names = sorted(cand)
    scores = {n: np.full(len(onset), np.nan) for n in ARMS}
    scores["B0_persistence"] = np.zeros(len(onset))          # history is reliable by construction
    # B2 is not fitted; the v0.6 pilot sanitised it (NaN -> column min) at export time.
    # Sanitising here instead is identical, because _sanitize is a deterministic
    # function of the whole column, and it keeps the dispersion statistics finite.
    scores["B2_acc_motion"] = _sanitize(onset.f_acc_motion.to_numpy(dtype=float))
    scores["R_random"] = np.random.default_rng(SEED).permutation(len(onset)).astype(float)

    b1_chosen, coefs = {}, {}
    for f in range(5):
        tr = np.flatnonzero(folds != f)          # FIX-0: fit on the OTHER folds
        va = np.flatnonzero(folds == f)          # FIX-0: score ONLY the held-out fold
        # B1: the rule is chosen on the TRAINING rows of this fold only
        best, best_name = -1.0, None
        for name in cand_names:
            s = _sanitize(cand[name][tr])
            from sklearn.metrics import average_precision_score
            ap_ = float(average_precision_score(y[tr], s))
            if ap_ > best:
                best, best_name = ap_, name
        b1_chosen[f"fold_{f}"] = {
            "rule": best_name, "train_auprc": round(best, 6),
            "train_subjects": fold_report[f]["train_subjects"],
            "n_train": int(len(tr)), "n_train_pos": int(y[tr].sum()),
            "selected_on": "TRAIN rows of this fold only",
        }
        scores["B1_best_rule"][va] = _sanitize(cand[best_name][va])
        for tag, cols in (("M1_hr_acc", M1_COLS), ("M2_plus_ppg", M2_COLS)):
            est = make_pipe().fit(onset.iloc[tr][cols], y[tr])
            scores[tag][va] = est.predict_proba(onset.iloc[va][cols])[:, 1]
            coefs.setdefault(tag, {})[f"fold_{f}"] = {
                "features": cols,
                "coefficients": {c: round(float(v), 6) for c, v in zip(cols, est[-1].coef_[0])},
                "intercept": round(float(est[-1].intercept_[0]), 6),
                "n_train": int(len(tr)), "n_train_pos": int(y[tr].sum()),
                "train_subjects": fold_report[f]["train_subjects"],
            }

    # every row must carry a finite score from every arm
    for n in ARMS:
        if not np.isfinite(scores[n]).all():
            raise RuntimeError(f"arm {n} has unassigned or non-finite scores")

    # ------------------------------------------------------------------ write the OOF table
    oof = onset[["participant", "session", "h_start", "t_start", "fold", "h_unreliable",
                 "t_unreliable", "t_missing", "t_error", "episode_id"]].copy()
    for n in ARMS:
        oof[f"score_{n}"] = _sanitize(scores[n])
    oof_path = a.out.with_name(a.out.stem + "_oof.csv")
    oof.to_csv(oof_path, index=False)

    # ------------------------------------------------------------------ result
    res = {
        "state": "PILOT_V3_DEV_ONLY_OOF_WRITTEN",
        "protocol": "Galaxy-HRGuard-v0.9-pilotV3",
        "seed": SEED,
        "exec_spec": str(a.exec_spec.name),
        "parent_spec": str(a.spec.name),
        "fix_applied": "FIX-0_correct_fold_direction",
        "fold_direction": {
            "rule": "fit on folds != f, score ONLY fold f",
            "fold_map": "identical to the v0.6 pilot (asserted before any fit)",
            "v06_defect": "v0.6 fitted on fold f and scored folds != f",
        },
        "data": {
            "universe_windows": int(len(uni)),
            "pairs_all": int(len(pairs)),
            "onset_population_rows": int(len(onset)),
            "onset_positive_windows": int(y.sum()),
            "onset_episodes": int(len(onset_ev_pilot)),
            "participants": int(onset.participant.nunique()),
            "cells": int(onset.groupby(["participant", "session"]).ngroups),
            "total_participant_hours": round(float(sum(hours.values())), 4),
            "participant_hours": {k: round(v, 4) for k, v in sorted(hours.items())},
            "onset_events_per_participant": {k: int(v) for k, v in
                                             onset_ev_pilot.groupby("participant").size().items()},
        },
        "folds": fold_report,
        "independence_assertions": independence,
        "B1_rule_selection_by_fold": b1_chosen,
        "model_coefficients_by_fold": coefs,
        "learner": {
            "model": "LogisticRegression", "C": 1.0, "class_weight": "balanced",
            "pipeline": "SimpleImputer(median) -> StandardScaler -> LogisticRegression",
            "max_iter": 2000, "random_state": SEED,
            "preprocessing_fitted_on": "training rows of the fold only",
            "threads": "4 (OMP/OPENBLAS/MKL/NUMEXPR/VECLIB)",
            "gpu": "not used",
        },
        "oof_rows": int(len(oof)),
        "oof_sha256": sha(oof_path),
        "evidence_sha256": {
            "features": sha(a.features), "universe": sha(a.universe),
            "receipt": sha(a.receipt), "spec": sha(a.spec), "exec_spec": sha(a.exec_spec),
            "frozen_oof_readonly": sha(a.frozen_oof),
            "code_this_file": sha(Path(__file__)),
            "code_pilot_pivot_reliability": sha(Path(__file__).with_name("pilot_pivot_reliability.py")),
            "code_hrguard": sha(Path(__file__).with_name("hrguard.py")),
            "code_hrguard_protocol_v2": sha(Path(__file__).with_name("hrguard_protocol_v2.py")),
        },
        "sealed_UNREAD": sorted(SEAL),
        "sealed_present_in_inputs": False,
    }
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    print(json.dumps({
        "onset_rows": int(len(onset)),
        "onset_episodes": int(len(onset_ev_pilot)),
        "participants": int(onset.participant.nunique()),
        "cells": int(onset.groupby(["participant", "session"]).ngroups),
        "fold_map": {str(f): fold_report[f]["test_subjects"] for f in range(5)},
        "n_train_per_fold": [fold_report[f]["n_train"] for f in range(5)],
        "n_train_pos_per_fold": [fold_report[f]["n_train_pos"] for f in range(5)],
        "b1_rules": {k: v["rule"] for k, v in b1_chosen.items()},
        "oof": str(oof_path),
    }, indent=2))


if __name__ == "__main__":
    main()
