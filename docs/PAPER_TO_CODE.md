# From the manuscript to the code

This file maps every equation, algorithm, reported quantity and figure panel in
the manuscript onto the code that produces it, and onto the artefact that proves
it. It exists because a reproduction package is only useful if a reader can go
from a sentence in the paper to one function and one number.

Three conventions:

- **Definition** means the rule the manuscript states.
- **Implementation** means the function that applies that rule.
- **Evidence** means a committed artefact. Where an artefact depends on
  per-window prediction records, it is named but not redistributed; see
  `docs/UNAVAILABLE.md`.
- Where the implementation and the manuscript text disagree, the disagreement is
  listed in the last section rather than smoothed over.

Constants quoted below are the frozen ones: 8 s window, 2 s stride, 10 bpm error
threshold, at least 4 usable samples, lead 10 s, cooldown 10 s, seed 20261103 for
the pilot and 20261104 for the resampling.

---

## 1. Measurement layer

| Manuscript item | Definition | Implementation | Evidence |
| --- | --- | --- | --- |
| Three-state label | `correct` if the device reports and \|watch − reference\| ≤ 10 bpm; `wrong` if it reports and the error exceeds 10 bpm; `insufficient` if the reference is valid but the window holds fewer than 4 usable watch samples | `hrguard.windows.label_windows`, constants in `configs/protocol.json → windowing` | `outputs/evidence/pivot/endpoint_audit_windows.csv` |
| Reference-valid window | window with a Polar H10 value available, so the three states are defined | `hrguard.endpoint.attach_reference` | same file, column `y_unreliable` |
| Clock rule | the offset is chosen by channel overlap only, never by heart-rate values | `hrguard.raw.select_offset` (`selection_uses_hr_values: false`) | `outputs/evidence/raw_audit_dev.json → subjects[*].time_alignment` |
| Cohort split | 18 development / 6 held-out by `sha256(seed + participant_id)`, first six held out | `hrguard.core.split` | `configs/protocol.json → split`; reproduces P08, P13, P17, P19, P20, P23 |
| E1, wrong-output share | `n_wrong / (n_wrong + n_refused)` over reference-valid windows | `hrguard.measure` (frozen estimand) | DEV 726/3,449 = 0.210496; held-out 147/1,213 = 0.121187 |
| E1 interval | participant-cluster percentile bootstrap, 8,000 reps | `hrguard.measure` → cluster bootstrap | DEV [0.720973, 0.859406] insufficient share ⇒ wrong share [0.140594, 0.279027]; held-out [0.049289, 0.210483] |
| Subject-equal variant | mean of per-participant shares, so a long session cannot outvote a short one | `hrguard.measure` | 0.1905505978 |
| Variance decomposition | η² for participant, intensity group, and their interaction | `hrguard.measure` | 0.4327 / 0.1283 / 0.4390 |

## 2. Prediction layer (five arms)

| Manuscript item | Definition | Implementation | Evidence |
| --- | --- | --- | --- |
| Pair geometry | history window H = [s, s+8 s), target T = [s+10 s, s+18 s); one row per pair on the 2 s grid | `hrguard.arms.build_pairs` | `outputs/evidence/pivot/crossfit.json → data.pairs_all` |
| Onset population | pairs whose history window was itself reliable; failures already running before observability are excluded from the recall denominator | `hrguard.arms.onset_episodes` | 20,171 rows, 141 episodes, 16 participants |
| B0 persistence | constant score, the chance reference | `hrguard.arms.cross_fit` (`score_B0_persistence`) | AUROC 0.5000 by construction |
| B1 best rule | four candidate single-feature rules, the rule chosen on the **training rows of each fold** | `hrguard.arms.rule_scores` + fold loop in `cross_fit` | AUROC 0.6118; chosen rule per fold in `crossfit.json → b1_rules` |
| B2 acceleration + motion | `acc_motion` alone | `cross_fit` | AUROC 0.8234 |
| M1 = HR state + ACC | 5 features: valid-HR fraction, HR age, vendor HR std, vendor HR delta, acc motion | `arms.M1_COLS`, `arms.make_pipeline` | AUROC 0.8305 |
| M2 = M1 + PPG | 10 features, adding PPG concentration, entropy, peak presence, PPG–HR disagreement, ACC–PPG overlap | `arms.M2_COLS` | AUROC 0.8822 |
| R random | seeded permutation of the rows, the floor a real model must clear | `cross_fit` (`R_random`) | AUROC 0.5064 |
| Fixed learner | median imputation → standardisation → logistic regression, C = 1.0, balanced class weight, `max_iter` 2000, seed 20261103, no search | `arms.make_pipeline`; `tests/test_arms.py` asserts no search object exists | `crossfit.json → learner` |
| Cross-fitting | participant-grouped 5-fold; fit on `folds != fi`, score on `folds == fi` | `arms.cross_fit`, invariants asserted in code | `crossfit.json → folds`: no participant on both sides, ≤ 4 scored per fold, every row scored once |
| Out-of-fold table | one row per pair with all six arm scores, the fold and the episode id | `arms.cross_fit → oof`; written by `scripts/13_cross_fit.py` | not redistributed (participant-level), see `docs/UNAVAILABLE.md` |

The inverted-fold defect and its fix are documented in
`docs/PROTOCOL_NOTES.md`; the audit that found it is archived as
`legacy/original_dev/audit_inverted_groupkfold.py`.

## 3. Deployment layer (online alerting)

Three views, deliberately not interchangeable. Each states its own lead rule and
its own denominator in the output record, so a number cannot be quoted without
the rule that produced it.

| Manuscript item | Definition | Implementation | Evidence |
| --- | --- | --- | --- |
| Offline order | greedy placement over the whole score order, global budget; the ceiling a causal policy is compared against | `hrguard.online.greedy_alarms` | `online.json → policies` (offline reference), Fig. 10b |
| Controlled causal view | per-participant running quantile of **past** scores plus a proportional controller that corrects the level from alarms already placed; strictly positive lead required | `online.causal_online_alarms(control=True, strict_lead=True)` | `online.json → policies.controlled`; recall@40 = 0.2908 |
| Uncontrolled causal view | same running quantile without the controller; zero-lead detections are counted | `causal_online_alarms(control=False, strict_lead=False)` | `online.json → policies.uncontrolled` |
| Cross-threshold view | cutoff calibrated on the **training folds'** pooled out-of-fold scores only; zero-lead detections counted; also requires 100 warm-up windows | `online.cross_threshold_alarms` | `online.json → policies.crossthreshold`; `cutoff_by_fold` recorded per fold |
| Budget | alarms per participant-hour ∈ {5, 10, 20, 40} | `arms.BUDGETS_PER_HOUR` | `online.json → budget_target_alarms` |
| Recall denominator | onset episodes, not positive windows; the code raises if handed a positive-window frame | guard in `greedy_alarms` | `online.json → denominator_kind` |
| Monitored hours | sum over participants of (session span + one window) / 3.6e6 | `arms.participant_hours` | `online.json → monitored_hours` = 14.38 |

## 4. Statistical layer

| Manuscript item | Definition | Implementation | Evidence |
| --- | --- | --- | --- |
| AUROC | tie-corrected Mann–Whitney, pooled over rows | `hrguard.stats.auroc` | `crossfit.json → arms[*].auroc` |
| AUROC interval | participant-cluster bootstrap, 2,000 reps, seed 20261104; undefined resamples recorded as 0.5 so the interval keeps nominal coverage | `stats.cluster_bootstrap_auroc` | `crossfit.json → arms[*].ci` |
| AUPRC | average precision, reported per participant and as a subject-macro mean | `stats.average_precision`, `stats.subject_macro_auprc` | `crossfit.json → arms[*].auprc` |
| Paired comparison | one difference per participant, percentile interval on the mean, Wilcoxon signed-rank, plus the share of total gain carried by the best one and three participants | `stats.paired_bootstrap` | `online.json → paired`, Fig. S1 |
| Re-sampling unit | participant everywhere; the unit is stated in the output of every interval | `stats.*`, `online.participant_cluster_bootstrap` | `configs/protocol.json → statistics.resampling_unit` |

## 5. Figure-by-figure map

Sheet names refer to the 18-panel workbook produced by
`scripts/15_build_figure_data.py`. Row counts are from the current build.

| Panel | What it plots | Function | Rows |
| --- | --- | --- | --- |
| Fig. 1 | study design and evaluation framework | none — schematic, recorded as `NOT_APPLICABLE` | 1 |
| Fig. 2a | unreliable windows split into wrong / no output, both cohorts | `figuredata.cohort_counts` | 4 |
| Fig. 2b | insufficient share among failures with 95% CI, 50% reference line | `figuredata.confidence` | 2 |
| Fig. 3 | per-participant failure composition | `figuredata.participants` | 21 |
| Fig. 4a | one wrong-value episode, four signal tracks | `figuredata.trace_panel(..., "wrong")` → participant P16 | 1,374 |
| Fig. 4b | one no-output episode, gaps preserved | `figuredata.trace_panel(..., "insufficient")` → P02 | 1,798 |
| Fig. 5 | duration survival curves of the two failure classes | `figuredata.ccdf` | 57 |
| Fig. 6 | availability against conditional accuracy per participant | `figuredata.availability` | 16 |
| Fig. 7 | conditional accuracy against full correct coverage (dumbbell, up to 23.2 pp) | `figuredata.coverage_gap` | 16 |
| Fig. 8a | three-state composition per activity, ordered by unreliable share | `figuredata.activity_states` | 60 |
| Fig. 8b | how a failure presents itself per activity | `figuredata.activity_failures` | 20 |
| Fig. 9 | population composition over the common denominator | `figuredata.population` | 6 |
| Fig. 10a | AUROC ladder of the six arms | `figuredata.auroc_ladder` | 6 |
| Fig. 10b | recall against alarm budget, controlled view | `figuredata.recall_curve` | 20 |
| Fig. S1 | per-participant gain of M2 over B2 at 20 alarms/h (range −14.3 to +33.3 pp) | `figuredata.subject_gains` | 16 |
| Fig. S2 | budget audit, controlled view | `figuredata.budget_audit("controlled")` | 20 |
| Fig. S3 | budget audit, uncontrolled view | `budget_audit("uncontrolled")` | 20 |
| Fig. S4 | budget audit, cross-threshold view | `budget_audit("crossthreshold")` | 20 |

Two panels require raw recordings and are therefore skipped, with the status
`NOT_PRODUCED_MISSING_INPUT`, when the builder is run without `--raw`: Fig. 4a
and Fig. 4b. No panel is ever filled with a placeholder.

## 6. Narrative claims and their numbers

| Claim in the text | Number | Where it comes from |
| --- | --- | --- |
| Most unreliable windows carry no output at all | 87.9% held-out, 79.0% development | Fig. 2a / Fig. 2b |
| The wrong-output share is stable across cohorts | 0.1212 vs 0.2105, overlapping intervals | E1 for both cohorts |
| Accuracy over delivered values flatters the device | up to 23.2 pp for one participant | Fig. 7 |
| Motion separates the arms | B2 0.8234 against B1 0.6118 | Fig. 10a |
| PPG adds discrimination beyond HR state and motion | M2 0.8822 against M1 0.8305 | Fig. 10a |
| Better ranking does not automatically buy earlier alarms | at 40 alarms/h B2 0.2908 against M2 0.2624 | Fig. 10b |
| Gains are concentrated, not uniform | 5 of 16 participants lose recall under M2 | Fig. S1 |
| The budget is a real constraint, not a suggestion | realised rate within a few percent of nominal in all three views | Fig. S2–S4 |

## 7. Known disagreements between text and code

Recorded here rather than resolved silently.

1. **Fig. S1 caption range.** The caption states a lower bound of −5.9 pp; the
   frozen data give −14.3 pp (P11: B2 = 14.3%, M2 = 0.0%). The panel and this
   package use the data. The caption needs correcting.
2. **Monitored hours.** The historical records store per-participant hours rounded
   to four decimals, summing to 14.3802; the current implementation sums the
   window grid exactly, giving 14.38. Alarms and detected episodes are identical
   in both; only per-hour rates move, by at most 5.4e-4 relative, far below the
   precision any panel is drawn at.
3. **Percent arithmetic.** A few columns differ in the last bit
   (≈1.4e-14) because the historical export sometimes computed `100·k/n` and
   sometimes `100·(k/n)`. The current code reproduces each column's original form
   so that the comparison against the frozen workbook is exact in 16 of 18
   panels; the remaining two are the hours case above.
4. **Online policy naming.** The historical records label the three views
   `pilot_v2_cvfix`, `pilot_v3` and `pilot_v3`; the current records use
   `online_runq + proportional_controller`, `online_runq` and
   `online_crossthreshold`. Same three policies, unambiguous names.

## 8. Where to look next

- `docs/PROTOCOL_NOTES.md` — the inverted-fold defect, the lead rules, and the
  three online views explained side by side.
- `docs/UNAVAILABLE.md` — what cannot be redistributed or reproduced, and why.
- `legacy/original_dev/` — the scripts that produced the frozen records, with
  SHA256 digests.
