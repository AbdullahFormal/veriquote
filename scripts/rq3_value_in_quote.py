"""RQ3, a different approach: check that the quote states the answer.

    python scripts/rq3_value_in_quote.py

The span checker asks whether the quote exists; the entailment checkers and the
judge ask whether it supports the claim sentence. A third question is cheaper
and more literal: after normalisation, does the quote itself state the value
the model answered (T category, grade; histology terms)? It reuses the audit's
deterministic extractor (`audit.value_supported`) on the quote rather than on
the report, so it costs nothing and needs no model.

Scores compared per cell, all records, AUROC and recall at 10% FPR:
  rule          abstentions flagged (free)
  gen+rule      general NLI, abstentions ranked first
  vq+rule       value-in-quote, abstentions first (ties broken by general NLI)
  judge+rule    the LLM judge, abstentions first
DeLong: vq+rule vs judge+rule and vs gen+rule, Holm across the 12 cells.
Writes results/rq3_value_in_quote.json.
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
from tbv import audit, scoring  # noqa: E402
import revision_analysis as ra  # noqa: E402


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    adj[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    return adj


def main():
    rows, tests = [], []
    for (m, f, c), df in sorted(ra.checker_runs().items()):
        ab = df.abstained.astype(bool).values
        err = df.is_error.values.astype(bool)
        vq = np.array([False if a else bool(audit.value_supported(str(e), str(p), f))
                       for e, p, a in zip(df.evidence.fillna(""), df.predicted, ab)])
        g = df.nli_general.fillna(.5).values.astype(float)
        j = df.judge_score.fillna(.5).values.astype(float)

        def routed(s):
            s = s.copy()
            s[ab] = -10.0
            return s
        S = {"rule": np.where(ab, 0.0, 1.0), "gen+rule": routed(g),
             "vq+rule": routed(vq.astype(float) + 0.5 * g),  # value-in-quote first, NLI breaks ties
             "judge+rule": routed(j)}
        row = dict(field=f, model=m, cond=c, n=len(df),
                   vq_rate_answered=round(float(vq[~ab].mean()), 3),
                   err_if_vq=round(float(err[vq].mean()), 3),
                   err_if_not_vq=round(float(err[~vq & ~ab].mean()), 3))
        for k, s in S.items():
            d = scoring.errors_caught_at_fpr(s, err)
            row[k] = [round(float(d.auroc), 3), round(float(d.recall_at_fpr[0.10]), 3)]
        rows.append(row)
        K = list(S)
        M = np.vstack([-S[k] for k in K])
        auc, cov = ra.delong(M[:, err], M[:, ~err])
        for a_, b_ in [("vq+rule", "judge+rule"), ("vq+rule", "gen+rule")]:
            i, k2 = K.index(a_), K.index(b_)
            dd = auc[i] - auc[k2]
            v = cov[i, i] + cov[k2, k2] - 2 * cov[i, k2]
            tests.append(dict(field=f, model=m, cond=c, a=a_, b=b_, diff=round(float(dd), 3),
                              p=float(2 * (1 - stats.norm.cdf(abs(dd) / math.sqrt(v)))) if v > 0 else 1.0))
    t = pd.DataFrame(tests)
    t["p_holm"] = t.groupby(["a", "b"]).p.transform(holm)
    r = pd.DataFrame(rows)
    summ = {}
    for f, g in r.groupby("field"):
        summ[f] = {k: [round(float(np.mean([v[0] for v in g[k]])), 3), round(float(np.mean([v[1] for v in g[k]])), 3)]
                   for k in ("rule", "gen+rule", "vq+rule", "judge+rule")}
        summ[f]["vq_rate_answered"] = round(float(g.vq_rate_answered.mean()), 3)
        summ[f]["err_if_vq"] = round(float(g.err_if_vq.mean()), 3)
        summ[f]["err_if_not_vq"] = round(float(g.err_if_not_vq.mean()), 3)
        for (a_, b_), tt in t[t.field == f].groupby(["a", "b"]):
            summ[f][f"{a_} vs {b_}"] = {"diffs": tt["diff"].tolist(),
                                        "sig_up": int(((tt["diff"] > 0) & (tt.p_holm < .05)).sum()),
                                        "sig_down": int(((tt["diff"] < 0) & (tt.p_holm < .05)).sum())}
    # Gating: answer only when the quote states the value (cite cells).
    lab = pd.read_csv(os.path.join(ROOT, "release", "label_audit", "label_audit.csv"))
    gate = []
    for (m, f, c), df in sorted(ra.checker_runs().items()):
        if c != "cite":
            continue
        ab = df.abstained.astype(bool).values
        ok = ~df.is_error.values.astype(bool)
        vq = np.array([False if a else bool(audit.value_supported(str(e), str(p), f))
                       for e, p, a in zip(df.evidence.fillna(""), df.predicted, ab)])
        st = df.barcode.map(lab[lab.field == f].set_index("barcode").status).fillna("absent").values
        sup = np.isin(st, ["stated", "ambiguous", "term_present"])
        gate.append(dict(field=f, model=m, acc_all=round(float(ok.mean()), 3),
                         acc_gated=round(float(ok[vq].mean()), 3), coverage_gated=round(float(vq.mean()), 3),
                         acc_gated_label_supported=round(float(ok[vq & sup].mean()), 3)))
    out = {"by_field": summ, "cells": rows, "gating_cite": gate}
    with open(os.path.join(ROOT, "results", "rq3_value_in_quote.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
