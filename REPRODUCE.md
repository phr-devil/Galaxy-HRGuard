# Reproducing the reported results

This document is the operational companion to `README.md`. It lists every
supported command, its input, its output and the number you should see.
`README.md` explains the study; `docs/PAPER_TO_CODE.md` explains how each number
maps to a function and to a manuscript panel.

All commands below are run from the repository root after installation. Replace
`$OUT` with an output directory and set `HRGUARD_DATA` to the folder containing
the participant directories (`P02/GalaxyWatch/...` and so on). On Windows
PowerShell use `$env:HRGUARD_DATA = "C:\path\to\data\raw"` and `$OUT = "outputs"`
instead of the shell `export` / variable forms shown here.

## 1. No licensed data required

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
python -m pip install -U pip
python -m pip install -e ".[test]"
python scripts/reproduce.py check
python scripts/reproduce.py demo
```

`check` imports all 19 public modules, runs the full unit suite and rebuilds the
headline confirmation record from committed aggregate artefacts. Success is
`check OK: imports, unit tests and headline reassembly`; the unit suite is
currently 99 tests. `demo` prints a five-window synthetic example of the
three-state label, the E1 ratio and a toy AUROC; it writes nothing.

The step can also be run directly if you want to see the underlying commands:

```bash
python -m pytest -q
python scripts/11_build_result.py
diff <(python -c "import json;print(json.dumps(json.load(open('outputs/V1_7_CONFIRMATION_RESULT.json')),sort_keys=True,indent=1))") \
     <(python -c "import json;print(json.dumps(json.load(open('evidence/V1_7_CONFIRMATION_RESULT.json')),sort_keys=True,indent=1))")
```

Expected: 99 passed and no diff apart from `generated_at` / `output_path`.

## 2. Development measurement (requires the dataset)

```bash
export HRGUARD_DATA=/path/to/GalaxyPPG/extracted
python scripts/reproduce.py dev --out $OUT
```

This runs stages 01–06 and 11. Inputs are only the raw participant folders and
the committed protocol constants. Outputs and the check to perform:

| Stage | Output | Expected |
| --- | --- | --- |
| 01 | `$OUT/evidence/raw_audit_dev.json` | 18 audited, 16 ready; P01 and P07 marked `MISSING_REQUIRED_FILE` |
| 02 | `$OUT/evidence/window_probe_dev.json` | 8 s windows, 2 s stride, no interpolation |
| 03 | `$OUT/evidence/dev_features.csv` | resampled legal channels only |
| 04 | `$OUT/evidence/pivot/endpoint_audit_windows.csv` | 24,924 reference-valid windows: 21,475 correct, 726 wrong, 2,723 no output; E1 = 0.210496 |
| 05 | `$OUT/evidence/pivot/pivot_features.csv` | legal feature table, receipt at `$OUT/evidence/feature_receipt.json` |
| 06 | console state | `DEV_VERIFY_OK`, all frozen estimands unchanged |
| 11 | `$OUT/V1_7_CONFIRMATION_RESULT.json` | identical to `evidence/V1_7_CONFIRMATION_RESULT.json` |

The exploratory analyses behind Table 3 are separate commands on the same raw
root: `scripts/07_gap_imputation.py`, `08_motion_blocks.py`,
`09_null_contrast.py`, `10_outage_peak.py`. They take no arguments.

The held-out confirmation is **not** re-run. `scripts/12_verify_result.py`
re-derives the committed record from the held-out files only when
`HRGUARD_SEALED_AUTHORIZED=1` and never twice; those files are not distributed.

## 3. Five-arm prediction and out-of-fold scores

```bash
python scripts/reproduce.py predict --out $OUT
# equivalent direct command:
python scripts/13_cross_fit.py \
  --features $OUT/evidence/pivot/pivot_features.csv \
  --universe $OUT/evidence/pivot/endpoint_audit_windows.csv \
  --out $OUT/evidence/pivot/crossfit.json
```

Inputs: stage-05 features and stage-04 windows. Outputs: `crossfit.json` and
`crossfit_oof.csv` (participant-level; not redistributed).

Expected in `crossfit.json → data`: 23,324 pairs, 20,171 onset rows, 617
positive target windows, 141 onset episodes, 16 participants, 14.38 h. Expected
AUROC with participant-cluster intervals:

| Arm | AUROC | 95% CI |
| --- | --- | --- |
| B0 persistence | 0.500 | [0.500, 0.500] |
| B1 best rule | 0.612 | [0.574, 0.649] |
| B2 acc + motion | 0.823 | [0.790, 0.863] |
| M1 HR + acc | 0.830 | [0.794, 0.868] |
| M2 + PPG | 0.882 | [0.849, 0.915] |
| Random | 0.506 | [0.476, 0.530] |

The script asserts that no participant appears on both sides of a fold, each
fold scores at most four participants and every row gets exactly one score.

## 4. Online alerting at every budget

```bash
python scripts/reproduce.py online --out $OUT
# equivalent direct command:
python scripts/14_online_audit.py \
  --oof $OUT/evidence/pivot/crossfit_oof.csv \
  --universe $OUT/evidence/pivot/endpoint_audit_windows.csv \
  --policy all --out $OUT/evidence/pivot/online.json
```

All three views — controlled, uncontrolled, cross-threshold — are written at
5, 10, 20 and 40 alarms per participant-hour. Every record must carry
`denominator_kind: "onset_episode"` and `n_onset_episodes: 141`. Controlled
recall at 40/h for the best arm is 0.2908; at 5/h recall is at most 0.078.

The all-budget agreement with the frozen ancestor implementation is committed
as `evidence/online_policy_crosscheck.json` (460 stored comparisons; 60 direct
function comparisons, all `0.00e+00`). It can be regenerated by the maintainer
with `scripts/verify_legacy_outputs.py`; ordinary users need no private inputs.

## 5. Figure plot data

```bash
python scripts/reproduce.py figures --out $OUT
# include Fig.2a/2b raw traces when the recordings are available:
python scripts/reproduce.py figures --out $OUT --with-traces --data "$HRGUARD_DATA"
# equivalent direct command:
python scripts/15_build_figure_data.py \
  --universe $OUT/evidence/pivot/endpoint_audit_windows.csv \
  --sealed evidence/V1_7_CONFIRMATION_RESULT.json \
  --crossfit $OUT/evidence/pivot/crossfit.json \
  --online $OUT/evidence/pivot/online.json \
  --out $OUT/figures/plot_data.xlsx
```

Output: `$OUT/figures/plot_data.xlsx` with `00_INDEX` and 18 panels in the order
they appear in the current manuscript (Fig.1, Fig.2a–c, Fig.3a–c, Fig.4a–b,
Fig.5a–c, Fig.6a–b, Fig.S1, Fig.S2a–c). Every index row gives the row count,
the source file and a verification status. Without `--raw` the two trace
panels are marked `NOT_PRODUCED_MISSING_INPUT`; no values are invented. Fig.1
is a schematic and is recorded as `NOT_APPLICABLE`.

Values are not placeholders: 16 of 18 panels are bit-identical to the frozen
audit export. The other two differ only in per-hour rates because the frozen
record rounded participant hours to 14.3802 h while the exact grid sum is
14.38 h. See `docs/PAPER_TO_CODE.md`, sections 6 and 8.

One command chains the entire data-dependent pipeline:

```bash
python scripts/reproduce.py all --out $OUT --with-traces
```

Use `--dry-run` before any command to print the exact commands without running
them; this needs no dataset.

## 6. Where each result appears in the paper

| Result | Manuscript location | Section here |
| --- | --- | --- |
| Three-state counts, E1 and intervals | Abstract, §3.4–3.5, §4.2, Table 2, Fig.3 | 2 |
| Availability / conditional accuracy / coverage gap | §4.3, Fig.5 | 2, 5 |
| Activity heterogeneity, exploratory Table 3 | §4.4–4.6, Fig.4 | 2, 5 |
| Five-arm AUROC ladder | §3.6, §4.5, Fig.6a | 3 |
| Online recall under a fixed budget | §3.6, §4.5, Fig.6b | 4 |
| Per-participant gains and controller audit | Fig.S1, Fig.S2 | 4, 5 |
| Confirmation claim and its boundary | §4.1, Table 2 | 2 |

## 7. Boundaries

- No held-out confirmation run, no hyperparameter search, no model changes.
- No licensed recordings, per-window OOF tables or per-participant recall tables
  are distributed. They are keyed to real study participants.
- The manuscript `.docx` and the rendered figures are not distributed; plot
  *data* are. A plotted number can be checked; the original typesetting cannot.
- `configs/protocol.json` is generated by `scripts/gen_configs.py`; a unit test
  fails if it drifts. Frozen evidence under `evidence/` is never rewritten by a
  reproduction command.
