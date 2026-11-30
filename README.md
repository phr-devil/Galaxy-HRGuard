# Galaxy-HRGuard

A reproducible study of how a wrist heart-rate device fails: **wrong values**
and **no value at all** are counted separately, on one common denominator.

When a wearable reports a heart rate it can be correct, wrong by more than
10 bpm, or silent. Accuracy computed over delivered values silently drops the
third case. Galaxy-HRGuard keeps it in the population, estimates how failures
split between the two modes, and asks whether the wrist signals that separate
reliable from unreliable windows can also produce useful warnings under a fixed
alarm budget. The predictive branch is a negative result, not an algorithm
claim.

## Main results

| Quantity | Development | Held-out confirmation |
| --- | --- | --- |
| Reference-valid 8 s windows | 24,924 | 7,713 |
| Wrong output | 726 | 147 |
| No output | 2,723 | 1,066 |
| Share of failures that are wrong (E1) | 0.2105 | 0.1212 |
| 95% participant-clustered interval | [0.1406, 0.2790] | [0.0493, 0.2105] |

The interval lies below the pre-registered 0.50 benchmark: when the device
fails, silence is more common than an erroneous value. On 20,171 onset pairs
from 16 evaluable participants (617 positive windows, 141 onset episodes), the
offline AUROC ladder is 0.500 persistence, 0.612 rule baseline, 0.823 motion,
0.830 HR + motion, 0.882 HR + motion + PPG, and 0.506 random. Under the
primary controlled policy at 40 alarms per participant-hour, the best model
recalls 29.1% of onset episodes; better offline ranking does not translate into
a proportional online gain.

## What is in the repository

| Path | Contents |
| --- | --- |
| `src/hrguard/` | The analysis as an importable package: measurement (`raw`, `windows`, `signals`, `endpoint`, `features`, `measure`), prediction (`arms`), deployment (`online`), statistics (`stats`) and plot data (`figuredata`). |
| `scripts/` | One stage per numbered script, plus the single public entry point `reproduce.py`. |
| `tests/` | 99 unit tests on synthetic fixtures; no network and no licensed data. |
| `configs/protocol.json` | Frozen constants and the participant split, generated from the modules by `scripts/gen_configs.py` and checked against them by a test. The split is **not** in a separate `cohort.json`. |
| `evidence/` | Committed aggregate records: confirmation ledger, claim freeze, independent recomputation and the all-budget policy crosscheck. |
| `docs/PAPER_TO_CODE.md` | Equation / claim / figure → function → evidence map, statistical populations, known disagreements and undistributed inputs. |
| `REPRODUCE.md` | Commands, inputs, outputs and expected values for every supported run. |
| `legacy/original_dev/` | Verbatim ancestor scripts with SHA256 digests. Not imported or executed. |
| `data/README.md` | How to obtain the licensed dataset. No participant data are stored here. |

## Install

Python 3.12 or newer. The frozen environment used Python 3.13.14, numpy 2.5.4,
pandas 3.1.0, scipy 1.18.1, scikit-learn 1.9.1 and openpyxl 3.1.5.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e ".[test]"
python scripts/reproduce.py check  # imports, tests and headline reassembly; no data needed
python scripts/reproduce.py demo   # five-window synthetic example; no data needed
```

On Windows, every command in `REPRODUCE.md` works with PowerShell paths; set
`$env:HRGUARD_DATA = "C:\path\to\GalaxyPPG\extracted"` and pass `--out outputs`.
On Linux/macOS use `export HRGUARD_DATA=/path/to/extracted`.

## Data

The recordings are not redistributed. The study uses GalaxyPPG v1.0.0,
published under CC BY 4.0 at [Zenodo record 14635823](https://zenodo.org/records/14635823)
(DOI `10.5281/zenodo.14635823`), with upstream preprocessing code at
[Kaist-ICLab/GalaxyPPG-Supplementary-Code](https://github.com/Kaist-ICLab/GalaxyPPG-Supplementary-Code).
Download the archive, extract it or use `hrguard.prepare.unpack_dev`, and point
`HRGUARD_DATA` at the folder containing `P02/...`, `P03/...` and so on. Only the
18 development participants are assigned by the frozen hash rule; P01 and P07
fail the source audit, leaving 16 evaluable participants. The six held-out
participants (P08, P13, P17, P19, P20, P23) are named in `configs/protocol.json`
but their files are not distributed.

## Quick use

```bash
# Everything that can run without the recordings:
python scripts/reproduce.py check
python scripts/reproduce.py demo

# With the licensed dataset:
export HRGUARD_DATA=/path/to/extracted
python scripts/reproduce.py dev --out outputs                 # measurement, stages 01-06
python scripts/reproduce.py predict --out outputs             # five arms + OOF, stage 13
python scripts/reproduce.py online --out outputs              # 3 views x 4 budgets, stage 14
python scripts/reproduce.py figures --out outputs --with-traces  # 18 panels, stage 15
# or: python scripts/reproduce.py all --out outputs --with-traces

python scripts/reproduce.py --dry-run all --out outputs       # inspect commands first
```

See `REPRODUCE.md` for each stage's expected output and `docs/PAPER_TO_CODE.md`
for the manuscript mapping. The generator writes `outputs/`, which is ignored
by git; committed evidence under `evidence/` is never rewritten.

## What can and cannot be reproduced

Reproducible from the licensed data: the three-state labels, window universe,
legal feature table, frozen estimands and intervals, the five-arm cross-fitting,
all three online policies at all four budgets, and the 18 plot-data panels.

Not reproduced here: the held-out confirmation is single-shot and is never
re-run; participant-keyed feature and out-of-fold tables are not published; the
manuscript and the rendered figures are not distributed, so a plotted number can
be checked but the original typesetting cannot. These boundaries are argued in
`docs/PAPER_TO_CODE.md`, section 10. No held-out prediction or alerting result
exists, and there was no hyperparameter search.

## Verification status

| Check | Result |
| --- | --- |
| `pip install -e ".[test]"`, imports, `pytest -q` | 99 passed on Python 3.13.14 and 3.12 under GitHub Actions |
| Window universe from raw development files | 24,924 windows, 726 wrong, 2,723 no output |
| Frozen development estimands | all agree to `0.00e+00` |
| Five-arm cross-fitting | 20,171 onset rows, 141 episodes, 14.38 h; AUROC 0.500 / 0.612 / 0.823 / 0.830 / 0.882 / 0.506 |
| All-budget policy crosscheck | 460 stored comparisons, 60 direct calls; `0.00e+00` function-level difference |
| Figure plot data | 16 of 18 panels bit-identical to the frozen export; two differ only through hours rounding (14.38 vs 14.3802 h) |
| Protocol export | `configs/protocol.json` equals the generator output |

Known manuscript issues are recorded in `docs/PAPER_TO_CODE.md`, section 8:
the Fig.S1 caption gives −5.9 pp where the data give −14.3 pp, and earlier
figure numbers (`Fig10a`, `FigS3`) must not be used in place of the current
Fig.6a and Fig.S2. Neither manuscript was modified.

## Licence and citation

No open-source licence has been granted; see `LICENSE`. The upstream dataset is
a separate work under CC BY 4.0. `CITATION.cff` describes this software. The
manuscript is not yet published, so no article DOI is asserted.

> Galaxy-HRGuard v0.1.0. Three-state reliability measurement for wrist heart
> rate. https://github.com/phr-devil/Galaxy-HRGuard
