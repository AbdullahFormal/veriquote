"""Revision v2: does the verifier ranking hold where the report states the label?

    python scripts/rq3_label_supported.py

Errors are defined against the registry, and an abstention is always an error.
Where the report does not state the registry's value, part of the "error" target
is the registry's mismatch rather than the model's. Here every checker is
re-scored on label-supported records only (audit status stated / ambiguous /
term_present), where an error is unambiguously the model's, on the RQ3 cells and
on the untouched test split. Writes results/rq3_label_supported.json.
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

SUP = ["stated", "ambiguous", "term_present"]


def score(df, field, status):
    st = df.barcode.map(status).fillna("absent").values
    keep = np.isin(st, SUP)
    df = df[keep].reset_index(drop=True)
    ab = df.abstained.astype(bool).values
    err = df.is_error.values.astype(bool)
    g = df.nli_general.fillna(.5).values.astype(float)
    cl = df.nli_medical.fillna(.5).values.astype(float)
    vq = np.array([False if a else bool(audit.value_supported(str(e), str(p), field))
                   for e, p, a in zip(df.evidence.fillna(""), df.predicted, ab)])

    def routed(s):
        s = s.copy()
        s[ab] = -10.0
        return s
    S = {"rule": np.where(ab, 0.0, 1.0), "clin+rule": routed(cl), "gen+rule": routed(g),
         "vq+rule": routed(vq + 0.5 * g)}
    if "judge_score" in df and df.judge_score.notna().any():
        S["judge+rule"] = routed(df.judge_score.fillna(.5).values.astype(float))
    out = {"n": int(len(df)), "errors": int(err.sum()), "abstained": int(ab.sum())}
    for k, s in S.items():
        if err.sum() < 5 or (~err).sum() < 5:
            continue
        d = scoring.errors_caught_at_fpr(s, err)
        out[k] = [round(float(d.auroc), 3), round(float(d.recall_at_fpr[0.10]), 3)]
    # same cell, all records, for comparison
    return out


def main():
    lab = pd.read_csv(os.path.join(ROOT, "release", "label_audit", "label_audit.csv"))
    status = {f: g.set_index("barcode").status for f, g in lab.groupby("field")}
    res = {"rq3_cells": {}, "test_split": {}}
    for (m, f, c), df in sorted(ra.checker_runs().items()):
        res["rq3_cells"][f"{m}|{f}|{c}"] = score(df, f, status[f])
    for (m, f), rid in sorted(vh.test_checker_runs().items()):
        df = pd.DataFrame(runlog.load_records(rid))
        res["test_split"][f"{m}|{f}"] = score(df, f, status[f])
    with open(os.path.join(ROOT, "results", "rq3_label_supported.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    for part, d in res.items():
        print("==", part)
        for k, r in d.items():
            print(f"{k:38s} n={r['n']:3d} err={r['errors']:3d} ab={r['abstained']:3d} " +
                  " ".join(f"{s}={r[s]}" for s in ("rule", "clin+rule", "gen+rule", "vq+rule", "judge+rule") if s in r))


if __name__ == "__main__":
    main()
