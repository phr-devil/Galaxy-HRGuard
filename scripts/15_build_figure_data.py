#!/usr/bin/env python
"""Stage 15: plot data for every figure, as a workbook.

One sheet per panel, in the order the figures appear in the manuscript.  The
numbers come from the window universe, the committed held-out aggregates and the
two audit summaries of stages 13 and 14 - never from a previous workbook.

The two example traces (Fig.4a, Fig.4b) need the licensed raw files; without
`--raw` and `--audit` those two sheets are reported as not produced and the rest
is still written.

Example:

    python scripts/15_build_figure_data.py \
        --universe outputs/evidence/pivot/endpoint_audit_windows.csv \
        --sealed   evidence/V1_7_CONFIRMATION_RESULT.json \
        --crossfit outputs/evidence/pivot/crossfit.json \
        --online   outputs/evidence/pivot/online.json \
        --raw      "$HRGUARD_DATA" --audit outputs/evidence/raw_audit_dev.json \
        --out      outputs/figures/plot_data.xlsx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from hrguard import figuredata


def offsets_from_audit(path: Path) -> dict:
    audit = json.loads(path.read_text(encoding="utf-8"))
    return {sid: v["time_alignment"]["selected_offset_ms"]
            for sid, v in audit["subjects"].items()
            if v.get("state") == "READY_FOR_WINDOW_CHECK"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--universe", required=True, type=Path)
    ap.add_argument("--sealed", required=True, type=Path,
                    help="committed confirmation record; its aggregates are read, not recomputed")
    ap.add_argument("--crossfit", type=Path, help="stage 13 summary JSON")
    ap.add_argument("--online", type=Path, help="stage 14 audit JSON")
    ap.add_argument("--raw", type=Path, help="raw data root, for the two example traces")
    ap.add_argument("--audit", type=Path, help="raw audit JSON, for the clock offsets")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    universe = pd.read_csv(a.universe)
    sealed = json.loads(a.sealed.read_text(encoding="utf-8"))
    crossfit = json.loads(a.crossfit.read_text(encoding="utf-8")) if a.crossfit else None
    online = json.loads(a.online.read_text(encoding="utf-8")) if a.online else None
    offsets = offsets_from_audit(a.audit) if (a.raw and a.audit) else None

    sheets = figuredata.build(universe, sealed, crossfit=crossfit, online=online,
                              raw_root=a.raw, offsets=offsets)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    figuredata.write_workbook(a.out, sheets)

    status = sheets["_status"]
    print(json.dumps({"out": str(a.out),
                      "sheets": {k: {"status": v,
                                     "rows": (len(sheets[k]) if k in sheets else 0)}
                                 for k, v in status.items()}}, indent=1))
    missing = [k for k, v in status.items() if v == "NOT_PRODUCED_MISSING_INPUT"]
    if missing:
        print(f"not produced (missing input): {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
