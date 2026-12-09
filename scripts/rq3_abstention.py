"""RQ3 robustness: how much of each checker's signal is recognising abstentions?

    python scripts/rq3_abstention.py

Every abstention ("not stated") is scored wrong, because every record carries a
registry value. A checker that scores the claim "the grade is not stated" as
unsupported therefore catches every abstention -- but so does a free rule that
reads the answer. A deployment routes abstentions without a checker. This
script reports, per cell:

  * the abstention rule alone (score = answered or not);
  * each checker as in the main table (all records);
  * each checker with the rule (abstentions ranked first, then the checker);
  * each checker on answered records only, with DeLong tests (Holm across the
    12 cells per comparison).

Writes results/rq3_abstention.json and results/rq3_abstention.csv.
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

K = ["span_score", "nli_general", "nli_medical", "judge_score", "mc_roberta_quote", "mc_deberta_report",
     "alignscore_report"]
COMPS = [("judge_score", "nli_general"), ("nli_medical", "nli_general"), ("judge_score", "nli_medical")]


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    adj[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    return adj


def m(scores, err):
    d = scoring.errors_caught_at_fpr(scores, err)
    return [round(float(d.auroc), 3), round(float(d.recall_at_fpr[0.10]), 3)]


def main():
    x = pd.read_parquet(os.path.join(ROOT, "results", "extra_checkers.parquet"))
    rows, tests = [], []
    for (mod, f, c), df in sorted(ra.checker_runs().items()):
        e = x[(x.model == mod) & (x.field == f) & (x.condition == c)].drop_duplicates("barcode").set_index("barcode")
        df = df.join(e, on="barcode", rsuffix="_x")
        ab = df.abstained.astype(bool).values
        err = df.is_error.values.astype(bool)
        row = dict(field=f, model=mod, cond=c, n=len(df), abstained=int(ab.sum()),
                   abstained_wrong=int(err[ab].sum()), errors=int(err.sum()), rule=m((~ab).astype(float), err))
        a = df[~ab]
        ea = a.is_error.values.astype(bool)
        for k in K:
            s = df[k].fillna(0.5).values.astype(float)
            sr = s.copy()
            sr[ab] = -1.0
            row[f"{k}|all"] = m(s, err)
            row[f"{k}|rule"] = m(sr, err)
            row[f"{k}|answered"] = m(a[k].fillna(0.5).values.astype(float), ea)
        rows.append(row)
        S = np.vstack([-a[k].fillna(0.5).values.astype(float) for k in K])
        auc, cov = ra.delong(S[:, ea], S[:, ~ea])
        for p_, q_ in COMPS:
            i, j = K.index(p_), K.index(q_)
            d = auc[i] - auc[j]
            v = cov[i, i] + cov[j, j] - 2 * cov[i, j]
            tests.append(dict(field=f, model=mod, cond=c, a=p_, b=q_, diff=round(float(d), 3),
                              p=float(2 * (1 - stats.norm.cdf(abs(d) / math.sqrt(v)))) if v > 0 else 1.0))
    t = pd.DataFrame(tests)
    t["p_holm"] = t.groupby(["a", "b"]).p.transform(holm)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(ROOT, "results", "rq3_abstention.csv"), index=False)

    summ = {}
    for f, g in r.groupby("field"):
        s = {"abstention_share": round(float(g.abstained.sum() / g.n.sum()), 3),
             "abstentions_share_of_errors": round(float(g.abstained_wrong.sum() / g.errors.sum()), 3),
             "rule": [round(float(np.mean([v[0] for v in g.rule])), 3), round(float(np.mean([v[1] for v in g.rule])), 3)]}
        for k in K:
            for mode in ("all", "rule", "answered"):
                vals = g[f"{k}|{mode}"]
                s[f"{k}|{mode}"] = [round(float(np.mean([v[0] for v in vals])), 3), round(float(np.mean([v[1] for v in vals])), 3)]
        for p_, q_ in COMPS:
            tt = t[(t.field == f) & (t.a == p_) & (t.b == q_)]
            s[f"answered:{p_}-{q_}"] = {"diffs": tt["diff"].tolist(), "sig_up": int(((tt["diff"] > 0) & (tt.p_holm < .05)).sum()),
                                         "sig_down": int(((tt["diff"] < 0) & (tt.p_holm < .05)).sum())}
        summ[f] = s
    with open(os.path.join(ROOT, "results", "rq3_abstention.json"), "w", encoding="utf-8") as fh:
        json.dump({"by_field": summ, "tests": t.to_dict("records")}, fh, indent=1)
    for f, s in summ.items():
        print("==", f, {k: v for k, v in s.items() if not k.startswith("answered:")})
        for k, v in s.items():
            if k.startswith("answered:"):
                print("  ", k, v)


if __name__ == "__main__":
    main()
