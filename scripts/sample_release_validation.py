"""Blind validation sample for the released label-audit rows.

    python scripts/sample_release_validation.py

The earlier validations checked the audit's explanation of model ERRORS. This
checks the release itself: is a row's status (stated / ambiguous / contradicted
/ absent; term present / absent) what a reader of the report would say?
10 rows per status per field from the study cohorts, excluding every report
used in either earlier validation sample. The status goes to a separate key
file so review packets can be built without it.
"""
from pathlib import Path

import pandas as pd

import sys

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "runs" / "_audit"
# round 1 validated the original extractor; round 2 (after the fixes it
# prompted) excludes every report used in any earlier sample, round 1 included
ROUND = int(sys.argv[1]) if len(sys.argv) > 1 else 1
suffix = "" if ROUND == 1 else f"{ROUND}"
lab = pd.read_csv(ROOT / "release" / "label_audit" / "label_audit.csv")
lab = lab[lab.in_study_cohort == 1]
seen = set(pd.read_csv(A / "audit_validation.csv").barcode) | set(pd.read_csv(A / "validation2_sample.csv").barcode)
if ROUND > 1:
    seen |= set(pd.read_csv(A / "release_val_sample.csv").barcode)
lab = lab[~lab.barcode.isin(seen)]

parts = []
for (field, status), g in lab.groupby(["field", "status"]):
    parts.append(g.sample(min(10, len(g)), random_state=11 + 100 * (ROUND - 1)))
s = pd.concat(parts).sample(frac=1, random_state=5 + ROUND).reset_index(drop=True)
s.insert(0, "n", range(1, len(s) + 1))
s[["n", "barcode", "field", "registry_value"]].to_csv(A / f"release_val{suffix}_sample.csv", index=False)
s[["n", "status", "stated_values"]].to_csv(A / f"release_val{suffix}_key.csv", index=False)
print(len(s), "rows;", s.groupby("field").size().to_dict())
