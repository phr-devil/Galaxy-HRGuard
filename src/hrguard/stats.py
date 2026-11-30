"""The statistics the manuscript reports, with the resampling unit stated once.

Two rules run through every function here.

  The participant is the resampling unit.  Windows inside a participant are not
  independent observations, so an interval that resamples windows is too narrow
  by construction.  Every interval in this module resamples or averages over
  participants.

  A pooled number and a participant-equal number answer different questions and
  are never mixed.  `subject_macro_*` averages per-participant values with equal
  weight; the callers that report pooled values say so.

Nothing here fits, tunes or selects.  These are closed-form or resampling
procedures on scores that were produced elsewhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Two distinct bootstrap budgets live in this package.  The paired comparison
# uses 10,000 resamples with the pilot seed; the AUROC interval uses 2,000 with
# the later resampling seed.  Naming both constants prevents the exported
# protocol from quoting one seed for the other procedure.
DEFAULT_BOOT = 10000
DEFAULT_SEED = 20261103
AUROC_BOOT_REPS = 2000
AUROC_BOOT_SEED = 20261104


def auroc(y, s) -> float:
    """Rank-based AUROC over the finite scores."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(y) == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def average_precision(y, s) -> float:
    from sklearn.metrics import average_precision_score
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(y) == 0 or y.min() == y.max():
        return float("nan")
    return float(average_precision_score(y, s))


def subject_macro_auprc(y, s, groups) -> dict:
    """Equal-weight mean of per-participant AUPRC.

    Participants with a single class in the evaluation set are skipped, because
    AUPRC is undefined there; `n_scored` says how many contributed.
    """
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    groups = np.asarray(groups)
    per: dict[str, float | None] = {}
    for g in pd.unique(groups):
        m = groups == g
        yy = y[m]
        per[str(g)] = (None if yy.min() == yy.max() else average_precision(yy, s[m]))
    valid = [v for v in per.values() if v is not None]
    return {"macro": float(np.mean(valid)) if valid else float("nan"),
            "n_scored": len(valid), "per_participant": per}


def paired_bootstrap(diffs, higher_is_better: bool = True,
                     n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED) -> dict:
    """Participant-paired bootstrap of a mean difference.

    `diffs` holds one value per participant (second arm minus first).  The
    interval is the percentile interval of the resampled mean, the test is a
    two-sided Wilcoxon signed-rank on the same values, and the concentration
    fields say how much of the total positive gain rides on the best one or
    three participants - the difference between "the model helps" and "the model
    helps four people".
    """
    d = np.asarray([x for x in diffs if x is not None], dtype=float)
    if len(d) == 0:
        return {"n": 0, "mean_diff": None, "median_diff": None, "ci95_mean_diff": [None, None],
                "p_wilcoxon": None, "n_second_better": 0, "n_second_worse": 0, "n_tied": 0,
                "top1_share_of_total_gain": None, "top3_share_of_total_gain": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(d, zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
    except Exception:                                    # pragma: no cover - scipy absent
        p = None
    sign = 1.0 if higher_is_better else -1.0
    gain = sign * d
    pos = gain[gain > 0]
    top1 = float(pos.max() / pos.sum()) if len(pos) else 0.0
    top3 = float(np.sort(pos)[::-1][:3].sum() / pos.sum()) if len(pos) else 0.0
    return {"n": int(len(d)), "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
            "ci95_mean_diff": [float(lo), float(hi)], "p_wilcoxon": p,
            "n_second_better": int((gain > 0).sum()), "n_second_worse": int((gain < 0).sum()),
            "n_tied": int((gain == 0).sum()),
            "top1_share_of_total_gain": top1, "top3_share_of_total_gain": top3}


def cluster_bootstrap_auroc(y, s, groups, n_boot: int = AUROC_BOOT_REPS,
                            seed: int = AUROC_BOOT_SEED) -> dict:
    """95% interval for a pooled AUROC, resampling participants with replacement.

    The scores are fixed; only the participant composition is resampled.  A
    resample whose AUROC is undefined (one class, or a constant score) is
    recorded as 0.5 rather than dropped, so the interval keeps its nominal
    coverage instead of silently shrinking.
    """
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(pd.unique(groups)))
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx[g] for g in pick])
        yy, ss = y[ii], s[ii]
        if yy.min() == yy.max() or np.all(ss == ss[0]):
            vals.append(0.5)
            continue
        vals.append(roc_auc_score(yy, ss))
    return {"point": auroc(y, s), "ci_lower": float(np.percentile(vals, 2.5)),
            "ci_upper": float(np.percentile(vals, 97.5)),
            "n_boot": int(n_boot), "n_participants": int(len(uniq)), "seed": int(seed)}
