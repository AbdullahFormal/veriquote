"""Sensitivity of the value-in-quote score to its tie-breaker weight.

    python scripts/vq_weight_sensitivity.py

s = v + lam * s_gen, abstentions ranked first. Any lam < 1 keeps every answer
whose quote states its value above every answer whose quote does not, so lam
only orders records within those two groups; lam >= 1 lets entailment override
the literal check. We report AUROC and recall at 10% FPR for lam in a grid, on
the validation cells (cite) and on the untouched test split.

Writes results/vq_weight_sensitivity.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
from tbv import audit, runlog, scoring  # noqa: E402
import revision_analysis as ra  # noqa: E402
import vq_heldout as vh  # noqa: E402

LAMS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0, 2.0)


def evaluate(df, field):
    ab = df.abstained.astype(bool).values
    err = df.is_error.values.astype(bool)
    v = np.array([False if a else bool(audit.value_supported(str(e), str(p), field))
                  for e, p, a in zip(df.evidence.fillna(""), df.predicted, ab)]).astype(float)
    g = df.nli_general.fillna(.5).values.astype(float)
    out = {}
    for lam in LAMS:
        s = v + lam * g
        s[ab] = -10.0
        d = scoring.errors_caught_at_fpr(s, err, fprs=(0.10,))
        out[str(lam)] = [round(float(d.auroc), 3), round(float(d.recall_at_fpr[0.10]), 3)]
    return out


def main():
    seen = set()
    for f in vh.SEEN_FILES:
        p = os.path.join(vh.A, f)
        if os.path.exists(p):
            seen |= set(pd.read_csv(p).barcode)
    res = {"validation": {}, "test": {}}
    for (m, f, c), df in sorted(ra.checker_runs().items()):
        if c == "cite" and f in ("t", "grade"):
            res["validation"][f"{m}|{f}"] = evaluate(df.reset_index(drop=True), f)
    for (m, f), rid in sorted(vh.test_checker_runs().items()):
        if f not in ("t", "grade"):
            continue
        df = pd.DataFrame(runlog.load_records(rid))
        df = df[~df.barcode.isin(seen)].reset_index(drop=True)
        res["test"][f"{m}|{f}"] = evaluate(df, f)
    with open(os.path.join(ROOT, "results", "vq_weight_sensitivity.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    for split, cells in res.items():
        print(split)
        for k, v in cells.items():
            print("  ", k, v)


if __name__ == "__main__":
    main()
