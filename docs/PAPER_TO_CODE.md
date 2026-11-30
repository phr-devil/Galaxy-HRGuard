# Manuscript → code → evidence

This is the scientific audit trail. Every equation, reported quantity, arm and
figure panel in the manuscript is mapped to the function that produces it and to
the artefact that can be checked. It is deliberately separate from `README.md`
(how to use the package) and `REPRODUCE.md` (what to run).

Conventions: **definition** is the rule the manuscript states; **implementation**
is the function applying it; **evidence** is a committed aggregate artefact.
Where a manuscript sentence and the code disagree, the disagreement is listed in
section 8 rather than smoothed over. The frozen constants are: 8 s window, 2 s
stride, 10 bpm error threshold, at least 4 usable samples, 10 s lead and
cooldown, pilot seed 20261103, resampling seed 20261104.

---

## 1. The statistical populations are different; do not mix them

| Population | n | Used for |
| --- | --- | --- |
| Assigned development participants | 18 | frozen hash split |
| Evaluable development participants | 16 | P01 and P07 fail the source audit (missing required files) |
| Reference-valid development windows | 24,924 | 21,475 correct / 726 wrong / 2,723 no output |
| Unreliable development windows | 3,449 | E1 = 726 / 3,449 = 0.210496 |
| Reference-valid held-out windows | 7,713 | 6,500 correct / 147 wrong / 1,066 no output |
| Unreliable held-out windows | 1,213 | E1 = 147 / 1,213 = 0.121187 |
| All (H, T) pairs on the 2 s grid | 23,324 | geometry before onset restriction |
| Onset population rows | 20,171 | AUROC and AUPRC; history window was reliable |
| Positive target windows in that population | 617 | prevalence 0.0306, not the recall denominator |
| Unreliable runs in pair space | 185 | intermediate grouping, not quoted in the paper |
| Onset episodes | 141 | **recall denominator**; first target window observable |
| Episode-duration classes | 195 no-output / 135 wrong | Fig.2c only; classified separately, not the 141 |

The 20,171 rows are therefore a subset of the 23,324 pairs, and the 141 episodes
are a further reduction to deduplicated onset events. Reporting recall over the
617 positive windows would change the question and inflate the denominator.

Evidence: `evidence/V1_7_CONFIRMATION_RESULT.json`,
`evidence/v1_6/v1_6_confirmation_ledger.json`, and the stage-13 summary written
to `outputs/evidence/pivot/crossfit.json`
(`data.pairs_all`, `data.onset_population_rows`, `data.onset_positive_windows`,
`data.onset_episodes`).

## 2. Measurement layer

| Manuscript item | Definition | Implementation | Evidence |
| --- | --- | --- | --- |
| Three-state label | `correct` when reported and \|watch − reference\| ≤ 10 bpm; `wrong` when the strict difference exceeds 10 bpm; `no output` when the reference is valid but fewer than 4 watch samples are usable | `hrguard.endpoint.build_universe`, constants in `configs/protocol.json → windowing` | `endpoint_audit_windows.csv` |
| Clock rule | chosen from channel overlap only; heart-rate values never enter the choice | `hrguard.raw.select_offset` (`selection_uses_hr_values: false`) | raw audit JSON → `subjects[*].time_alignment` |
| Cohort split | `sha256(seed + participant_id)`, first six held out | `hrguard.core.split` | `configs/protocol.json → split` → P08, P13, P17, P19, P20, P23 |
| E1 | `n_wrong / (n_wrong + n_no_output)` | `hrguard.measure` | 0.210496 DEV; 0.121187 held-out |
| E1 interval | participant-cluster percentile bootstrap, 8,000 reps, seed 20261104 | `hrguard.measure.cluster_bootstrap` | DEV wrong share [0.140594, 0.279027]; held-out [0.049289, 0.210483] |
| Subject-equal E1b | unweighted mean of participant shares | `hrguard.measure` | 0.1905505978 DEV; 0.1160 held-out |
| Variance decomposition | η² for participant, intensity group and interaction | `hrguard.measure` | 0.4327 / 0.1283 / 0.4390 |

## 3. Prediction layer: five arms and the random reference

| Manuscript item | Definition | Implementation | Evidence |
| --- | --- | --- | --- |
| Pair geometry | H = [s, s+8 s), T = [s+10 s, s+18 s) | `hrguard.arms.build_pairs` | stage-13 `data.pairs_all` |
| Onset restriction | only runs whose first window had a reliable history | `hrguard.arms.onset_episodes` | `data.onset_episodes` = 141 |
| B0 persistence | constant chance score | `cross_fit` | AUROC 0.5000 by construction |
| B1 best rule | one of four single-feature rules picked on the **training rows of each fold** | `arms.rule_scores` + fold loop | 0.6118 [0.574, 0.649]; choices in `b1_rules` |
| B2 motion | `acc_motion` alone | `cross_fit` | 0.8234 [0.790, 0.863] |
| M1 HR + ACC | five features: valid-HR fraction, HR age, vendor HR std, vendor HR delta, acc motion | `arms.M1_COLS`, `arms.make_pipeline` | 0.8305 [0.794, 0.868] |
| M2 = M1 + PPG | ten features: adds PPG concentration, entropy, peak presence, PPG–HR disagreement, ACC–PPG overlap | `arms.M2_COLS` | 0.8822 [0.849, 0.915] |
| R random | seeded permutation of rows | `cross_fit` | 0.5064 [0.476, 0.530] |
| Fixed learner | median imputation → scaling → logistic regression, C = 1, balanced weights, max_iter 2000, seed 20261103, no search | `arms.make_pipeline` | stage-13 `learner`; test asserts no search object |
| Cross-fitting | 5 participant-grouped folds; fit on `folds != fi`, score `folds == fi` | `arms.cross_fit` | fold members disjoint, ≤4 scored per fold, one score per row |
| Out-of-fold table | one row per onset pair, six arm scores | `scripts/13_cross_fit.py` | not redistributed; see section 10 |

The inverted-fold defect of v0.6 is documented in section 9; the audit that
found it is archived in `legacy/original_dev/audit_inverted_groupkfold.py`.

## 4. Deployment layer: three views, four budgets

| View | Threshold source | Lead rule | Controller | Implementation |
| --- | --- | --- | --- | --- |
| Offline greedy | whole score order | strictly positive | none | `online.greedy_alarms` |
| Controlled (primary) | each participant's past scores | strictly positive | proportional | `online.causal_online_alarms(control=True)` |
| Uncontrolled | each participant's past scores | zero lead counted | none | `online.causal_online_alarms(control=False)` |
| Cross-threshold | training-fold scores only | zero lead counted | none | `online.cross_threshold_alarms` |

Budgets are 5, 10, 20 and 40 alarms per participant-hour. Recall is over the
141 onset episodes in every record; `denominator_kind` and `n_onset_episodes`
are written into each record. Controlled recall at 40/h is 0.2908 for the best
arm, and at most 0.078 at 5/h. Historical agreement is recorded in
`evidence/online_policy_crosscheck.json`: 460 stored-record comparisons over
all 5 arms × 4 budgets × 3 views, plus 60 direct calls to the ancestor
functions. All direct comparisons are `0.00e+00`; only the controlled policy's
per-hour rates differ from the stored record by at most 5.4e-4 (section 8, item 2).

## 5. Statistical layer

| Manuscript item | Definition | Implementation |
| --- | --- | --- |
| AUROC | tie-corrected Mann–Whitney, pooled over onset rows | `hrguard.stats.auroc` |
| AUROC interval | participant-cluster bootstrap, 2,000 reps, seed 20261104; undefined resamples scored 0.5, not dropped | `stats.cluster_bootstrap_auroc` |
| AUPRC | average precision, per participant and subject-macro mean | `stats.average_precision`, `stats.subject_macro_auprc` |
| Paired comparison | one difference per participant, percentile interval, Wilcoxon signed-rank, top-1/top-3 share of total gain | `stats.paired_bootstrap` |
| Resampling unit | participant everywhere | `configs/protocol.json → statistics.resampling_unit` |

## 6. Figure-by-figure map

Sheet names follow the **published** figure numbers. The frozen audit export
used an older working numbering; `legacy_sheet_name` in `00_INDEX` preserves the
one-to-one alias so the old export can still be compared. Row counts are from
the current build.

| Published panel | Sheet | Legacy sheet | Content | Function | Rows |
| --- | --- | --- | --- | --- | --- |
| Fig.1 | `01_Fig1` | `01_Fig1` | study framework, schematic | none, `NOT_APPLICABLE` | 1 |
| Fig.2a | `02_Fig2a` | `05_Fig4a` | wrong-output trace | `trace_panel(..., "wrong")` → P16 | 1,374 |
| Fig.2b | `03_Fig2b` | `06_Fig4b` | no-output trace | `trace_panel(..., "refused")` → P02 | 1,798 |
| Fig.2c | `04_Fig2c` | `07_Fig5` | failure-duration CCDF | `ccdf` | 57 |
| Fig.3a | `05_Fig3a` | `02_Fig2a` | unreliable composition, both cohorts | `cohort_counts` | 4 |
| Fig.3b | `06_Fig3b` | `03_Fig2b` | no-output share with CI | `confidence` | 2 |
| Fig.3c | `07_Fig3c` | `04_Fig3` | participant-level shares | `participants` | 21 |
| Fig.4a | `08_Fig4a` | `10_Fig8a` | three states by activity | `activity_states` | 60 |
| Fig.4b | `09_Fig4b` | `11_Fig8b` | failure mode by activity | `activity_failures` | 20 |
| Fig.5a | `10_Fig5a` | `12_Fig9` | population composition | `population` | 6 |
| Fig.5b | `11_Fig5b` | `08_Fig6` | availability vs conditional accuracy | `availability` | 16 |
| Fig.5c | `12_Fig5c` | `09_Fig7` | accuracy vs full correct coverage | `coverage_gap` | 16 |
| Fig.6a | `13_Fig6a` | `13_Fig10a` | AUROC ladder | `auroc_ladder` | 6 |
| Fig.6b | `14_Fig6b` | `14_Fig10b` | recall vs budget | `recall_curve` | 20 |
| Fig.S1 | `15_FigS1` | `15_FigS1` | per-participant gain at 20/h | `subject_gains` | 16 |
| Fig.S2a | `16_FigS2a` | `16_FigS2` | budget audit, controlled | `budget_audit("controlled")` | 20 |
| Fig.S2b | `17_FigS2b` | `17_FigS3` | budget audit, uncontrolled | `budget_audit("uncontrolled")` | 20 |
| Fig.S2c | `18_FigS2c` | `18_FigS4` | budget audit, cross-threshold | `budget_audit("crossthreshold")` | 20 |

Fig.2a and Fig.2b need the raw recordings; without `--raw` they are reported as
`NOT_PRODUCED_MISSING_INPUT`, never filled with placeholders. The two figures
that are actually SI panels are Fig.S1 and Fig.S2 in the latest manuscript;
older asset names (`FigS2` as "图S3") are not used here.

## 7. Claims and their numbers

| Claim | Number | Panel |
| --- | --- | --- |
| Absence dominates failure | 79.0% DEV, 87.9% held-out | Fig.3a, Fig.3b |
| Wrong share is below the 0.5 benchmark in both cohorts | 0.2105 and 0.1212 | Fig.3b, Table 2 |
| Accuracy over delivered values overstates coverage | up to 23.2 pp gap | Fig.5c |
| Motion separates the arms | B2 0.823 vs B1 0.612 | Fig.6a |
| PPG adds discrimination | M2 0.882 vs M1 0.830 | Fig.6a |
| Better ranking does not buy earlier alarms | at 40/h B2 0.2908 vs M2 0.2624 | Fig.6b |
| Gains are concentrated, not uniform | 5 of 16 participants lose under M2 | Fig.S1 |
| The controller, not the model, makes the budget real | deviation 8.2% / 54.3% / 80.5% | Fig.S2a–c |

## 8. Known disagreements and resolved issues

1. **Fig.S1 caption.** The manuscript says the gain range is −5.9 to +33.3 pp.
   The frozen data and the plotted panel give **−14.3** to +33.3 pp (P11:
   B2 = 14.3%, M2 = 0.0%). The caption needs correcting; no data were changed.
2. **Monitored hours.** Exact window-grid sum = 14.38 h; the frozen record
   stored per-participant hours rounded to 4 decimals, summing to 14.3802 h.
   Alarms, detections and recalls are identical; only per-hour rates move by
   ≤5.4e-4. The exact value is kept and the frozen record is untouched.
3. **Figure numbering.** The latest manuscript uses Fig.1–Fig.6 and
   Fig.S1–Fig.S2. Earlier working names (`Fig10a`, `FigS3`, `Fig8b`, …) appear
   in the legacy export and in the frozen asset files, not in this interface.
4. **Fig.6a (formerly Fig.10a) model ↔ AUROC mapping.** Checked against both
   the frozen export and the actual published PNG: B0 0.500, B1 0.612,
   B2 0.823, M1 0.830, M2 0.882, random 0.506. The correspondence is correct
   in the latest figure; the earlier number should no longer be cited.
5. **Percentage arithmetic.** A few columns differ in the last bit (≈1e-14)
   because the historical export alternated `100·k/n` and `100·(k/n)`. The
   current code preserves each column's original form so 16 of 18 panels are
   bit-identical; the other two are the hours case above.
6. **Online policy names.** Frozen records used `pilot_v2_cvfix` /
   `pilot_v3`; the current records use the policy names in section 4. The three
   procedures are the same; the new names state the lead and controller rules.

Nothing in the manuscript was edited. Items 1 and 4 are manuscript matters for
the authors; items 2, 3, 5 and 6 are documented code-level provenance.

## 9. Protocol traps that have already caused a wrong number

- **Inverted GroupKFold.** v0.6 fitted on `folds == fi` and scored the
  complement — every score came from a model that had seen that participant.
  The current code fits on the complement and asserts disjoint participants,
  ≤4 scored participants per fold and exactly one score per row.
- **Recall denominator.** Five overlapping 8 s windows are one event, not
  five. `online.greedy_alarms` rejects repeated event keys, and every record
  carries `denominator_kind: "onset_episode"`.
- **Three non-interchangeable views.** A controlled detection needs strictly
  positive lead; the other two count zero lead. Dropping the controller changes
  what is being compared, and bookkeeping must include alarms suppressed by
  the budget and cooldown, otherwise the controller never stops raising its
  level.
- **Two selection rules.** The wrong-value trace uses the *episode-mean* error
  closest to the cohort median (not the first window's error); the activity
  order uses the pooled unreliable share (not the no-output share alone).
  Violating either changes the panel while keeping every bar plausible.
- **Units.** `*_share` is 0–1, `*_pct` is 0–100. Missing values stay empty;
  a zero would silently enter a denominator it does not belong to.

## 10. What is not distributed, and why

- The licensed GalaxyPPG v1.0.0 recordings (Zenodo record 14635823). Stages
  01–06 and the two trace panels need them; no test does.
- The held-out recordings. The confirmation is single-shot and zero-fitting;
  `scripts/12_verify_result.py` refuses to run without explicit authorisation.
  The aggregate record and the split rule are committed.
- The per-window feature table, the out-of-fold table and per-participant
  recall tables: participant-keyed records of real people's device failures,
  with re-identification risk. Stages 13–15 run end to end for anyone holding
  the licensed dataset, but cannot be re-run from this repository alone.
- The manuscript `.docx` and the rendered figures. Plot *data* are committed;
  the original typesetting code is not. Fig.1 is a schematic with no series.
- A held-out result for the prediction or alerting branch: never run by design.
  Any hyperparameter search: none existed; the learner is fixed.

## 11. Crosscheck evidence

`evidence/online_policy_crosscheck.json` records the all-budget comparison of
the migrated policies against the frozen ones, with aggregate differences only.
`scripts/verify_legacy_outputs.py` can regenerate it when the maintainer supplies
the historical development tree and the out-of-fold table; external users do
not need those inputs. Everything else under `outputs/` is regenerable and is
ignored by git on purpose.
