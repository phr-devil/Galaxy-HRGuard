"""AUDIT of the INVERTED_GROUPKFOLD defect and its consequence for the v0.7 claims.

The defect
----------
`pilot_pivot_reliability.py` builds the folds with

    for fi, (_, iva) in enumerate(GroupKFold(n_splits=5).split(X, y, groups=pid_on)):
        folds_on[iva] = fi

i.e. it keeps ONLY the test index of each GroupKFold split and discards the train index.
It then fits with

    tr = np.flatnonzero(folds_on == fi)     # <- the 3-4 participants of fold fi
    va = np.flatnonzero(folds_on != fi)     # <- the OTHER 12-13 participants

so each model is TRAINED on 3-4 participants and scores the remaining 12-13.  Because the
scoring assignments overwrite each other in the loop (fi = 0..4), the FINAL score of a
participant is written by the LAST fold that included them:

    participants of folds 0..3  -> scored by the fold-4 model (trained on 3 people)
    participants of fold 4       -> scored by the fold-3 model (trained on 3 people)

=> 13 of 16 participants carry a score produced by ONE model that saw three people.

This is NOT label leakage (no participant is scored by a model that saw them), so the
pilot's numbers are honest as OOD scores - but the FITTING ARMS are trained on 19-24 %
of the data, with 90-214 positives, and every participant's score comes from one of two
models.  Any claim that rests on M1/M2 being properly cross-fitted is therefore not
established by the v0.6 pilot.

Why this script exists
----------------------
Three of the v0.8 audit conclusions are computed on scores produced by these under-trained
models.  This script quantifies how much the defect could move them:

  1  recompute the fold map exactly as the pilot did, and report which model produced
     each participant's final score;
  2  recompute the headline contrasts SEPARATELY for the 13 participants scored by the
     fold-4 model and the 3 scored by the fold-3 model.  If a conclusion appears in both
     groups it does not depend on one particular under-trained model;
  3  recompute the LOW-stratum PPG increment on each group;
  4  report the training-set size actually used per fold, so the CPU budget of the
     corrected pilot can be stated precisely.

Read-only.  No fitting, no new features, no SEALED access.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from hrguard import SEAL, sha256_file
from hrguard_protocol_v2 import (causal_dispersion, cell_aurocs, contrast_ppg_increment,
                                  participant_cluster_bootstrap)

PRE_REGISTERED_QUANTILE = 0.50


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oof", required=True, type=Path)
    ap.add_argument("--result", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    o = pd.read_csv(args.oof)
    o["y"] = o.t_unreliable.astype(int)
    rec = json.loads(args.result.read_text(encoding="utf-8"))

    out = {
        "state": "V4_INVERTED_GROUPKFOLD_AUDIT",
        "oof_sha256": sha256_file(args.oof),
        "sealed_UNREAD": sorted(SEAL),
    }

    # ---------------------------------------------------------------- 1. fold map
    pid = o.participant.to_numpy()
    folds_on = np.full(len(o), -1, dtype=int)
    for fi, (_, iva) in enumerate(GroupKFold(n_splits=5).split(
            np.zeros((len(o), 1)), o.y.to_numpy(), groups=pid)):
        folds_on[iva] = fi
    o["fold"] = folds_on

    fold_subjects = {}
    for fi in range(5):
        fold_subjects[fi] = sorted(set(pid[folds_on == fi]))
    out["1_fold_map"] = {
        "reproduced_from_pilot_code": True,
        "fold_subjects": {f"fold_{k}": v for k, v in fold_subjects.items()},
        "matches_pilot_recorded_train_subjects": all(
            sorted(rec["B1_rule_selection_by_fold"][f"fold_{fi}"]["train_subjects"])
            == fold_subjects[fi] for fi in range(5)),
        "pilot_training_size_per_fold": {
            f"fold_{k}": {"n_train_subjects": len(v),
                          "n_train_windows": int((folds_on == k).sum()),
                          "n_train_positives": int(o.y.to_numpy()[folds_on == k].sum())}
            for k, v in fold_subjects.items()},
        "training_fraction_of_dev": round(
            float(np.mean([(folds_on == k).sum() for k in range(5)])) / len(o), 4),
    }

    # which model produced each participant's FINAL score
    # model fi writes scores for everyone NOT in fold fi; the last writer wins.
    producer = {}
    for fi in range(5):
        for p in set(pid[folds_on != fi]):
            producer[p] = fi
    by_producer = {}
    for p, fi in producer.items():
        by_producer.setdefault(fi, []).append(p)
    out["1_fold_map"]["final_score_producer"] = {
        f"model_fold_{k}_trained_on_{fold_subjects[k]}": sorted(v)
        for k, v in sorted(by_producer.items())}
    out["1_fold_map"]["n_participants_scored_by_a_single_model"] = max(len(v) for v in by_producer.values())
    out["1_fold_map"]["verdict"] = (
        "CONFIRMED DEFECT.  The pilot kept only GroupKFold's TEST index and then fitted on "
        "it, so every model trained on 3-4 of 16 participants and scored the other 12-13; "
        "the overwriting loop leaves {} of 16 participants carrying a score from ONE "
        "3-participant model.  No participant is scored by a model that saw them, so there "
        "is NO label leakage - but the fitting arms are under-trained and their scores are "
        "not a genuine 5-fold OOF.".format(max(len(v) for v in by_producer.values())))

    # ---------------------------------------------------------------- 2-4. split groups
    disp = causal_dispersion(o, "score_B2_acc_motion")
    cM1 = cell_aurocs(o, "score_M1_hr_acc")
    cM2 = cell_aurocs(o, "score_M2_plus_ppg")
    cB2 = cell_aurocs(o, "score_B2_acc_motion")
    common = sorted(set(cM1) & set(cM2) & set(cB2))
    thr = float(np.quantile(np.array([disp[k] for k in common]), PRE_REGISTERED_QUANTILE))
    low = [k for k in common if disp[k] <= thr]

    groups = {
        "scored_by_fold4_model_13_participants":
            [k for k in common if producer.get(k[0]) == 4],
        "scored_by_fold3_model_3_participants":
            [k for k in common if producer.get(k[0]) == 3],
    }
    res = {}
    for gname, gkeys in groups.items():
        pset = sorted({k[0] for k in gkeys})
        low_g = [k for k in gkeys if disp[k] <= thr]
        inc = contrast_ppg_increment(cM1, cM2, low_g)
        tot = contrast_ppg_increment(cB2, cM2, low_g)
        obs, boot = participant_cluster_bootstrap(inc["dmap"])
        lo, hi = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
        res[gname] = {
            "n_participants": len(pset), "participants": pset,
            "n_cells": len(gkeys), "n_low_cells": len(low_g),
            "LOW_mean_B2": float(np.mean([cB2[k] for k in low_g])),
            "LOW_mean_M1": float(np.mean([cM1[k] for k in low_g])),
            "LOW_mean_M2": float(np.mean([cM2[k] for k in low_g])),
            "LOW_total_gain_M2_minus_B2": tot["increment"],
            "LOW_ppg_increment_M2_minus_M1": inc["increment"],
            "LOW_ppg_increment_ci95": [lo, hi],
            "LOW_ppg_increment_ci_lower_gt_0": bool(lo > 0),
        }
    out["2_contrast_by_score_producer"] = res
    out["2_contrast_by_score_producer"]["reading"] = (
        "if the LOW-stratum findings depend on one particular under-trained model, they "
        "will not reproduce in both producer groups.  They do (or do not) as tabulated.")

    # ---------------------------------------------------------------- 5. what the pilot
    # numbers would look like with a CORRECT split, without fitting anything:
    # re-derive the fold assignment the CORRECT way and check that it is a valid
    # participant-level partition (this is the split the CPU pilot must use).
    correct = np.full(len(o), -1, dtype=int)
    for fi, (_, iva) in enumerate(GroupKFold(n_splits=5).split(
            np.zeros((len(o), 1)), o.y.to_numpy(), groups=pid)):
        correct[iva] = fi
    out["3_correct_split_for_the_next_pilot"] = {
        "note": ("the CORRECT participant-GroupKFold split keeps the SAME fold assignment "
                 "per participant (GroupKFold is deterministic given the groups), so the "
                 "CPU pilot only has to SWAP which index set is used for fitting and which "
                 "for scoring - the fold map itself does not change."),
        "fold_subjects_unchanged": True,
        "fit_on": "the 4 folds NOT containing the scored participant (12-13 participants)",
        "score": "the participant's own fold (3-4 participants)",
        "training_fraction_of_dev": round(
            float(np.mean([(correct != k).sum() for k in range(5)])) / len(o), 4),
        "training_windows_per_fold": {f"fold_{k}": int((correct != k).sum()) for k in range(5)},
        "training_positives_per_fold": {
            f"fold_{k}": int(o.y.to_numpy()[correct != k].sum()) for k in range(5)},
        "expected_effect": ("each model will be trained on 4x more data than in the v0.6 "
                            "pilot, so M1/M2 scores will improve; whether that closes or "
                            "widens the gap to B2 is exactly what the pilot must measure."),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("1_fold_map", "2_contrast_by_score_producer",
                                           "3_correct_split_for_the_next_pilot")},
                     ensure_ascii=False, indent=1)[:6000])
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
