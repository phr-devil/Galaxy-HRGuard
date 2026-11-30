# What is not here, and why

This repository is deliberately incomplete in four ways. Each of them has a
reason, and none of them is an oversight. Where a number in the manuscript cannot
be re-derived from what is committed, that is stated instead of being papered
over with a stub.

## 1. The licensed dataset

GalaxyPPG v1.0.0 is not redistributed. It is published under CC BY 4.0 at Zenodo
record [14635823](https://zenodo.org/records/14635823); obtain it there and read
`data/README.md` for the intake path.

Consequence: every stage from `scripts/01_audit_raw.py` to
`scripts/06_dev_verify.py` needs the data. Nothing in `tests/` does — the 87 unit
tests run on synthetic fixtures with the same column contracts.

## 2. The held-out recordings and the one-shot confirmation

The six held-out participants are named in `configs/protocol.json` and their
counts are committed in `evidence/`. Their recordings are not distributed and
`scripts/12_verify_result.py` refuses to run unless `HRGUARD_SEALED_AUTHORIZED=1`
is set in the environment.

This is a design decision, not a limitation of the code. Re-running a one-shot
confirmation on inputs that have already been looked at does not confirm
anything; it re-measures. The confirmation record stands as it was produced.

What *can* be checked without the held-out files:

- the split rule reproduces the same six participants from the published seed;
- the headline record is reassembled from `evidence/` byte for byte by
  `scripts/11_build_result.py`;
- the independent recomputation recorded in
  `evidence/v1_7/v1_7_independent_verification.json` can be read and compared
  against `evidence/V1_7_CONFIRMATION_RESULT.json`.

## 3. Per-window and per-participant prediction tables

The out-of-fold table, the per-participant recall tables and the raw figure-data
workbook are not committed. They are keyed by participant and window, and the
participants are real people recruited for a study; publishing a per-window table
of their device failures is a re-identification risk even without names.

Consequence for the analysis stages:

| Stage | Available? | What is missing |
| --- | --- | --- |
| `13_cross_fit.py` | yes, given the feature table | needs `pivot_features.csv`, which needs the licensed data |
| `14_online_audit.py` | yes, given the out-of-fold table | needs the OOF table that stage 13 writes |
| `15_build_figure_data.py` | yes | needs the endpoint window table, the cross-fit record, the online record, and — for Fig. 4 only — the raw recordings |

Practically: the pipeline is complete and runnable end to end by anyone holding
the dataset, and it produces the same records the manuscript quotes. What cannot
be done is re-running it from this repository alone.

## 4. The manuscript and its typeset figures

`MANUSCRIPT_*.docx` and the rendered figure files are not in this repository. The
figure-*data* layer is: `scripts/15_build_figure_data.py` writes one sheet per
panel, with the manuscript order, the panel's provenance and its denominator. The
rendering code is not published, so a reader can verify a plotted value but not
the styling of the plot it appears in.

Fig. 1 is a schematic of the study design. It has no plotted series, and its
sheet is a single line recording that fact rather than an empty table pretending
to be data.

## 5. Things that cannot be recovered at all

- **The original hand-written figure selection for Fig. 4a.** The episode is now
  chosen by a stated rule (class-median duration, adequate context on both sides,
  mean error closest to the cohort median), implemented in
  `figuredata.pick_episode`. The rule reproduces the published example (P16 for
  the wrong-value trace, P02 for the no-output trace), but any earlier manual
  choice that history might have involved is not documented and is not claimed.
- **Any hyperparameter search.** There was none. The learner is fixed in
  `arms.make_pipeline`, and `tests/test_arms.py` fails if a search object appears
  in the module. A claim of "tuned" anywhere would be false.
- **A held-out result for the online alerting audit.** The deployment views were
  evaluated on the development cohort only, because the alarms were designed and
  diagnosed there. No held-out recall number exists, and none is quoted.

## 6. What is committed, precisely

```
evidence/V1_7_CONFIRMATION_RESULT.json          headline record, held-out counts and intervals
evidence/v1_6/v1_6_confirmation_ledger.json     per-participant development ledger
evidence/v1_6/v1_6_sealed_preflight.json        pre-confirmation state of the held-out files
evidence/v1_7/v1_7_claim_freeze.json            claims frozen before the confirmation ran
evidence/v1_7/v1_7_clock_rule_test.json         clock-rule unit record
evidence/v1_7/v1_7_criterion_audit.json         criterion audit at freeze time
evidence/v1_7/v1_7_independent_verification.json  independent recomputation
evidence/v1_7/sealed_file_manifest.json         file list and digests of the held-out set
```

Everything else under `outputs/` is regenerable and is ignored by git on purpose:
a committed output would become a second, silently diverging source of truth.
