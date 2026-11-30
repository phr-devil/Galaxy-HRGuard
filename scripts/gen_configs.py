#!/usr/bin/env python
"""Regenerate configs/protocol.json from the code that implements the protocol.

The configuration file is an export, not a second source of truth: every value
below is read from the module that enforces it, so the two cannot drift.
"""
from __future__ import annotations

import json
from pathlib import Path

from hrguard import arms, core, figuredata, measure, online, stats


def build_config() -> dict:
    """The export, as a dict.  `main` writes it; the test suite compares it."""
    return {
        "_generated_by": "scripts/gen_configs.py",
        "_note": "Exported from the implementing modules; do not edit by hand.",
        "split": {
            "seed": core.SEED,
            "rule": "participants sorted by sha256(seed + participant_id), first 6 held out",
            "held_out": sorted(core.SEAL),
            "development": sorted(core.DEV),
            "n_subjects_total": len(core.SUBJECTS),
        },
        "windowing": {
            "window_ms": measure.WINDOW_MS,
            "stride_ms": measure.STRIDE_MS,
            "error_threshold_bpm": measure.ERROR_THRESHOLD_BPM,
            "min_good_samples": measure.MIN_GOOD_HR,
        },
        "clock_rule": {
            "candidate_offsets_ms": measure.POLAR_CANDIDATE_OFFSETS_MS,
            "min_best_overlap": measure.MIN_BEST_OVERLAP,
            "min_margin_over_second": measure.MIN_MARGIN_OVER_SECOND,
            "selection_uses_hr_values": False,
        },
        "statistics": {
            "alpha_one_sided": measure.ALPHA,
            "resampling_unit": "participant",
            "bootstrap": "percentile, participant-clustered",
            "default_n_boot": measure.E1_BOOT_REPS,
            "seed": measure.E1_BOOT_SEED,
            "familywise_correction": "studentized max-T (Westfall-Young)",
        },
        "activity_groups": measure.ACTIVITY_GROUPS,
        "frozen_dev_reference": measure.DEV_REFERENCE,
        "frozen_dev_tolerance": measure.DEV_TOLERANCE,
        "prediction": {
            "task": "predict that the target window 10 s ahead is unreliable, from the history window",
            "history_window_ms": arms.WINDOW_MS,
            "stride_ms": arms.STRIDE_MS,
            "lead_ms": arms.LEAD_MS,
            "alarm_horizon_ms": arms.ALARM_HORIZON_MS,
            "cooldown_ms": arms.COOLDOWN_MS,
            "arms": list(arms.ARMS),
            "fitted_arms": list(arms.FITTED_ARMS),
            "onset_definition": ("unreliable episode whose first target window had a reliable "
                                 "history window; failures already running at first "
                                 "observability are not onsets"),
            "cv": {
                "scheme": "participant-grouped K-fold",
                "n_splits": 5,
                "fit_on": "folds != fi",
                "score_on": "folds == fi",
                "assertions": [
                    "no participant appears on both sides of a fold",
                    "no fold scores more than four participants",
                    "every row receives exactly one out-of-fold score",
                ],
            },
            "features": {
                "M1_hr_acc": list(arms.M1_COLS),
                "M2_plus_ppg": list(arms.M2_COLS),
            },
            "b1_candidate_rules": list(arms.RULE_NAMES),
            "learner": arms.LEARNER,
            "seed": arms.PILOT_SEED,
            "hyperparameter_search": "none; the learner is fixed",
        },
        "online_alerting": {
            "budgets_per_hour": list(arms.BUDGETS_PER_HOUR),
            "warmup_windows": online.WARMUP_WINDOWS,
            "controller_period_windows": online.CONTROLLER_PERIOD,
            "recall_denominator": "onset episodes, deduplicated",
            "monitored_hours": ("sum over participants of (last start - first start + one "
                                "window) / 3.6e6, from the window grid"),
            "views": {
                "offline": {
                    "function": "online.greedy_alarms",
                    "threshold_source": "the whole score order",
                    "lead_rule": "strictly positive lead",
                    "controller": None,
                    "interchangeable_with_causal": False,
                },
                "controlled": {
                    "function": "online.causal_online_alarms(control=True)",
                    "threshold_source": "the participant's own past scores only",
                    "lead_rule": "strictly positive lead",
                    "controller": "proportional, from alarms already placed",
                    "interchangeable_with_causal": False,
                },
                "uncontrolled": {
                    "function": "online.causal_online_alarms(control=False)",
                    "threshold_source": "the participant's own past scores only",
                    "lead_rule": "zero lead included",
                    "controller": None,
                    "interchangeable_with_causal": False,
                },
                "crossthreshold": {
                    "function": "online.cross_threshold_alarms",
                    "threshold_source": "pooled scores of the training folds only",
                    "lead_rule": "zero lead included",
                    "controller": None,
                    "interchangeable_with_causal": False,
                },
            },
        },
        "statistics_detail": {
            "auroc": "tie-corrected Mann-Whitney, pooled over rows",
            "auprc": "average precision, reported per participant and as a subject-macro mean",
            "paired_test": "two-sided Wilcoxon signed-rank on one difference per participant",
            "auroc_bootstrap_reps": stats.AUROC_BOOT_REPS,
            "paired_bootstrap_reps": stats.DEFAULT_BOOT,
            "auroc_bootstrap_seed": stats.AUROC_BOOT_SEED,
            "undefined_resamples": "recorded as 0.5, not dropped",
        },
        "figure_data": {
            "episode_max_gap_ms": figuredata.EPISODE_MAX_GAP_MS,
            "trace_pre_ms": figuredata.TRACE_PRE_MS,
            "trace_post_ms": figuredata.TRACE_POST_MS,
            "rest_bootstrap_reps": figuredata.REST_BOOT_REPS,
            "rest_bootstrap_seed": figuredata.REST_BOOT_SEED,
            "online_series": list(figuredata.ONLINE_MODELS),
            "missing_value_rule": "left empty; never zero-filled, interpolated or smoothed",
        },
    }


def main() -> int:
    cfg = build_config()
    out = Path(__file__).resolve().parents[1] / "configs" / "protocol.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
