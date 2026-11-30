# Release notes — draft for v0.1.0

This is a draft for the maintainer's review. No tag, GitHub Release or Zenodo
archive has been created.

## What this release contains

The complete research code for the Galaxy-HRGuard study: the three-state
measurement protocol, the five-arm offline prediction branch with
participant-grouped cross-fitting, three online alerting policies at four
budgets, the participant-level statistics, and plot data for every panel of the
current manuscript. A single entry point, `scripts/reproduce.py`, exposes a
no-data check, a synthetic demo and each data-dependent stage.

## Verified results

- 99 unit tests on synthetic fixtures, passing on Python 3.12 and 3.13, Linux
  and Windows; no network and no licensed data.
- Frozen development estimands reproduce to `0.00e+00`; the headline
  confirmation record is rebuilt from committed aggregates.
- Five-arm cross-fitting: 20,171 onset rows, 617 positive windows, 141 onset
  episodes, 14.38 h; AUROC 0.500 / 0.612 / 0.823 / 0.830 / 0.882 / 0.506.
- All three deployment views at 5, 10, 20 and 40 alarms/h: 460 stored-record
  comparisons and 60 direct comparisons with the ancestor functions, the
  latter all `0.00e+00`. See `evidence/online_policy_crosscheck.json`.
- 16 of 18 figure panels are bit-identical to the frozen export; the remaining
  two differ only through monitored-hours rounding (14.38 vs 14.3802 h).

## Known issues for the authors

- The Fig.S1 caption states a lower gain bound of −5.9 pp; the data and the
  published panel give −14.3 pp (P11).
- Earlier working figure numbers (`Fig10a`, `FigS3`) still appear in archived
  assets. The public interface uses the published Fig.1–6 and Fig.S1–S2.

## Deliberate exclusions

No licensed recordings, held-out confirmation run, participant-keyed feature or
out-of-fold tables, manuscript `.docx`, or rendered figure files. No licence has
been granted; see `LICENSE` and `CITATION.cff`.
