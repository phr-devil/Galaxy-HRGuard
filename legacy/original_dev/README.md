# Historical implementation, kept for traceability

These files are **verbatim copies** of the scripts that produced the frozen
records the public pipeline now regenerates.  They are not imported, not
executed by any test, and not part of the package.  They are here so that a
reader can compare the current implementation against the one that generated the
evidence, byte for byte.

| File | Original location | Role |
| --- | --- | --- |
| `extract_pivot_features.py` | project root | per-window feature extraction feeding the prediction arms |
| `pilot_pivot_reliability_v2.py` | project root | five-arm cross-fitting and the out-of-fold table (superseded by `hrguard.arms`) |
| `pilot_v3_corrected.py` | project root | the corrected cross-fitting direction after the inverted-fold defect |
| `audit_inverted_groupkfold.py` | project root | the audit that found the inverted split |
| `same_protocol_rules.py` | project root | B1 rule scores and the shared protocol constants |
| `verify_pivot_v2.py` | project root | independent recomputation of the controlled online view |
| `verify_pilot_v3.py` | project root | independent recomputation of the uncontrolled and cross-threshold views |
| `audit_pivot_endpoint.py` | project root | endpoint audit producing `endpoint_audit_windows.csv` |
| `probe_dev_windows.py` | project root | session ENTER/EXIT pairing and the window grid |
| `audit_raw_dev.py` | project root | device clock offsets and per-subject readiness |
| `build_figure_data.py` | `figure_data/scripts/` | the frozen per-panel builders (`sheet_f2`, `sheet_f3`, ...) |
| `build_all_figure_plot_data.py` | `figure_data/scripts/` | the 18-panel export that the current `figuredata` module reproduces |

`SHA256SUMS.txt` records the digest of every archived file as it was copied.  If a
copy and its digest disagree, the copy is wrong.

Where the current implementation deliberately differs from these files, the
reason is written down in `docs/PAPER_TO_CODE.md` rather than left to be
rediscovered.
