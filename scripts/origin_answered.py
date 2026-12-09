"""RQ5 robustness: checker AUROC by error origin on answered extractions only.

    python scripts/origin_answered.py

Same as the origin table in paper_numbers_v2.py, but abstentions are removed so
no checker gets credit for recognising "not stated" (see rq3_abstention.py).
Writes results/origin_answered.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import revision_analysis as ra  # noqa: E402

REG = {"registry_contradicts_text", "ambiguous_multiple", "abstained_label_absent"}
K = ["nli_general", "nli_medical", "judge_score"]


def main():
    a = pd.read_csv(os.path.join(ROOT, "runs", "_audit", "audit_v2.csv"))
    a["grp"] = np.where(a.mechanical_class.isin(REG), "registry", "model")
    out = {}
    for (m, f, c), df in ra.checker_runs().items():
        au = a[(a.model == m) & (a.field == f) & (a.condition == c)].drop_duplicates("barcode").set_index("barcode").grp
        df = df.assign(grp=df.barcode.map(au))
        df = df[~df.abstained.astype(bool)]
        corr = df[~df.is_error.astype(bool)]
        for g in ("model", "registry"):
            e = df[df.is_error.astype(bool) & (df.grp == g)]
            if len(e) < 10:
                continue
            for k in K:
                S = np.r_[-e[k].fillna(.5).values, -corr[k].fillna(.5).values]
                y = np.r_[np.ones(len(e)), np.zeros(len(corr))].astype(bool)
                auc, _ = ra.delong(S[y][None], S[~y][None])
                out.setdefault(f"{f}|{g}|{k}", []).append(float(auc[0]))
    res = {k: round(float(np.mean(v)), 3) for k, v in out.items()}
    for g in ("model", "registry"):
        res[f"overall|{g}"] = {k: round(float(np.mean(sum([out[f"{f}|{g}|{k}"] for f in ("t", "grade", "histology")], []))), 3) for k in K}
    with open(os.path.join(ROOT, "results", "origin_answered.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
