"""Revision v2: how many local labelled reports does recalibration need?

    python scripts/recalibration_size.py

With the threshold transferred from validation, Algorithm 1's false-alarm rate
holds on grade but drifts to 0.13-0.16 on T. A deployment would recalibrate on
its own reports. Here we simulate that on the untouched test split: draw k
labelled reports, set the 10%-FPR threshold on them, apply it to the remaining
test reports, and repeat 500 times. Reports the realised FPR (median and the
5-95% range across draws) and recall, against the transferred threshold.

Writes results/recalibration_size.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
from tbv import runlog, scoring  # noqa: E402
import e2e_heldout as eh  # noqa: E402
import vq_heldout as vh  # noqa: E402

KS = (25, 50, 100, 200)
REPS = 500
FPR = 0.10


def threshold(s, err):
    return scoring.errors_caught_at_fpr(s, err, fprs=(FPR,)).threshold_at_fpr[FPR]


def main():
    seen = set()
    for f in vh.SEEN_FILES:
        p = os.path.join(vh.A, f)
        if os.path.exists(p):
            seen |= set(pd.read_csv(p).barcode)
    e2e = json.load(open(os.path.join(ROOT, "results", "e2e_heldout.json"), encoding="utf-8"))
    rng = np.random.default_rng(0)
    res = {}
    for (model, field), rid in sorted(vh.test_checker_runs().items()):
        if field == "histology":
            continue
        df = pd.DataFrame(runlog.load_records(rid))
        df = df[~df.barcode.isin(seen)].reset_index(drop=True)
        s = eh.recipes(df, field)["alg1"][0]
        err = df.is_error.values.astype(bool)
        tr = e2e[f"{model}|{field}"]["recipes"]["alg1"]
        cell = {"n": int(len(df)), "transferred": {"fpr": tr["fpr_transfer"], "recall": tr["recall_transfer"]}}
        for k in KS:
            fprs, recs = [], []
            for _ in range(REPS):
                idx = rng.permutation(len(df))
                cal, ev = idx[:k], idx[k:]
                if err[cal].all() or (~err[cal]).all():
                    continue
                t = threshold(s[cal], err[cal])
                flag = s[ev] <= t
                fprs.append(flag[~err[ev]].mean())
                recs.append(flag[err[ev]].mean())
            fprs, recs = np.array(fprs), np.array(recs)
            cell[f"k={k}"] = {"fpr_median": round(float(np.median(fprs)), 3),
                              "fpr_p5_p95": [round(float(np.percentile(fprs, 5)), 3),
                                             round(float(np.percentile(fprs, 95)), 3)],
                              "share_fpr_le_0.12": round(float((fprs <= 0.12).mean()), 3),
                              "recall_median": round(float(np.median(recs)), 3)}
        res[f"{model}|{field}"] = cell
        print(model, field, "transferred", cell["transferred"])
        for k in KS:
            print("   ", k, cell[f"k={k}"])
    with open(os.path.join(ROOT, "results", "recalibration_size.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
