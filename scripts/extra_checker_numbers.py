"""RQ3 numbers for the grounding fact-checkers (MiniCheck, AlignScore).

    python scripts/extra_checker_numbers.py

Reads results/extra_checkers.parquet (scripts/run_extra_checkers.py) and the
12 checked cells, and writes results/extra_checker_numbers.json:
  * per cell: AUROC and recall at 10% FPR for every checker, old and new;
  * per field: mean AUROC, and how many cells each new checker beats the best
    of the original three, with DeLong tests against general NLI and the judge;
  * quote vs report mode: paired AUROC difference per cell;
  * measured cost per record.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
from tbv import scoring  # noqa: E402
import revision_analysis as ra  # noqa: E402

NEW = [f"{c}_{m}" for c in ("mc_roberta", "mc_deberta", "alignscore") for m in ("quote", "report")]
OLD = ["span_score", "nli_general", "nli_medical", "judge_score"]


def main():
    x = pd.read_parquet(os.path.join(ROOT, "results", "extra_checkers.parquet"))
    cr = ra.checker_runs()
    cells, tests = [], []
    for (m, f, c), df in sorted(cr.items()):
        e = x[(x.model == m) & (x.field == f) & (x.condition == c)].drop_duplicates("barcode").set_index("barcode")
        df = df.join(e[NEW], on="barcode")
        assert df[NEW].notna().all().all(), (m, f, c)
        err = df.is_error.values.astype(bool)
        row = dict(model=m, field=f, cond=c, errors=int(err.sum()))
        for k in OLD + NEW:
            d = scoring.errors_caught_at_fpr(df[k].fillna(0.5).values.astype(float), err)
            row[k] = [round(d.auroc, 3), round(d.recall_at_fpr[0.10], 2)]
        cells.append(row)
        ks = OLD + NEW
        S = np.vstack([-df[k].fillna(0.5).values.astype(float) for k in ks])
        auc, cov = ra.delong(S[:, err], S[:, ~err])
        for a in NEW:
            for b in ("nli_general", "nli_medical", "judge_score") + ((a.replace("_report", "_quote"),) if a.endswith("_report") else ()):
                i, j = ks.index(a), ks.index(b)
                dd = auc[i] - auc[j]
                var = cov[i, i] + cov[j, j] - 2 * cov[i, j]
                z = dd / math.sqrt(var) if var > 0 else 0.0
                tests.append(dict(model=m, field=f, cond=c, a=a, b=b, diff=round(float(dd), 3),
                                  p=float(2 * (1 - stats.norm.cdf(abs(z))))))
    t = pd.DataFrame(tests)
    # Holm across all comparisons of one (a, b) pair over the 12 cells
    t["p_holm"] = t.groupby(["a", "b"]).p.transform(
        lambda p: np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * np.sort(p.values)))[np.argsort(np.argsort(p.values))])
    c = pd.DataFrame(cells)
    summ = {}
    for f, g in c.groupby("field"):
        best_old = g[["nli_general", "nli_medical", "judge_score"]].map(lambda v: v[0]).max(axis=1)
        summ[f] = {k: {"mean_auroc": round(float(g[k].map(lambda v: v[0]).mean()), 3),
                       "mean_recall10": round(float(g[k].map(lambda v: v[1]).mean()), 3),
                       "cells_beating_best_original": int((g[k].map(lambda v: v[0]) > best_old).sum())}
                   for k in OLD + NEW}
    sig = (t.assign(sig=t.p_holm < 0.05, sign=np.sign(t["diff"]))
            .groupby(["field", "a", "b"]).apply(lambda g: f"{int(((g.sign > 0) & g.sig).sum())} up / {int(((g.sign < 0) & g.sig).sum())} down of {len(g)}",
                                                include_groups=False))
    cost = {k: round(float(x[f"{k}_s"].mean()), 4) for k in NEW}
    out = {"cells": cells, "field_summary": summ, "delong_holm": {"|".join(k): v for k, v in sig.items()}, "cost_s": cost}
    with open(os.path.join(ROOT, "results", "extra_checker_numbers.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for f, s in summ.items():
        print(f, {k: (v["mean_auroc"], v["mean_recall10"], v["cells_beating_best_original"]) for k, v in s.items()})
    print(json.dumps(out["delong_holm"], indent=0))
    print(cost)


if __name__ == "__main__":
    main()
