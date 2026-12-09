"""Held-out test of the value-in-quote check on the untouched test split.

    python scripts/vq_heldout.py

The value-in-quote check (rq3_value_in_quote.py) reuses the audit extractor,
which was developed partly on reports from the RQ3 cells. Here it is evaluated
on extractions from the test split -- reports never used for tuning, for the
extractor, or for any validation sample -- with the checker runs produced by
scripts/run_checkers.py on those extractions (entailment only, no judge).
Reports that appear in any validation sample are excluded as a guard.

Writes results/vq_heldout.json.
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
from tbv import audit, runlog, scoring  # noqa: E402
import revision_analysis as ra  # noqa: E402

A = os.path.join(ROOT, "runs", "_audit")
SEEN_FILES = ["audit_validation.csv", "validation2_sample.csv", "release_val_sample.csv", "release_val2_sample.csv"]


def test_checker_runs():
    out = {}
    for m in runlog.list_runs():
        c = m.get("config", {})
        if "checkers" not in m["name"] or m.get("status") != "complete":
            continue
        src = c.get("source_config") or {}
        if src.get("split") != "test" or src.get("condition") != "cite":
            continue
        key = (src.get("model"), src.get("field"))
        # prefer a run that includes the judge; otherwise the latest
        if key not in out or c.get("judge_model") or not out[key][1]:
            out[key] = (m["run_id"], bool(c.get("judge_model")))
    return {k: v[0] for k, v in out.items()}


def main():
    seen = set()
    for f in SEEN_FILES:
        p = os.path.join(A, f)
        if os.path.exists(p):
            seen |= set(pd.read_csv(p).barcode)
    res = {}
    for (model, field), rid in sorted(test_checker_runs().items()):
        df = pd.DataFrame(runlog.load_records(rid))
        n0 = len(df)
        df = df[~df.barcode.isin(seen)]
        ab = df.abstained.astype(bool).values
        err = df.is_error.values.astype(bool)
        vq = np.array([False if a else bool(audit.value_supported(str(e), str(p), field))
                       for e, p, a in zip(df.evidence.fillna(""), df.predicted, ab)])
        g = df.nli_general.fillna(.5).values.astype(float)
        cl = df.nli_medical.fillna(.5).values.astype(float)

        def routed(s):
            s = s.copy()
            s[ab] = -10.0
            return s

        def mt(s):
            d = scoring.errors_caught_at_fpr(s, err)
            return [round(float(d.auroc), 3), round(float(d.recall_at_fpr[0.10]), 3)]
        has_judge = "judge_score" in df and df.judge_score.notna().any()
        S = {"gen+rule": routed(g), "vq+rule": routed(vq.astype(float) + 0.5 * g)}
        if has_judge:
            S["judge+rule"] = routed(df.judge_score.fillna(.5).values.astype(float))
        K = list(S)
        M = np.vstack([-S[k] for k in K])
        auc, cov = ra.delong(M[:, err], M[:, ~err])
        tests = {}
        for b in K[:1] + K[2:]:
            i, k2 = K.index("vq+rule"), K.index(b)
            dd = auc[i] - auc[k2]
            v = cov[i, i] + cov[k2, k2] - 2 * cov[i, k2]
            tests[f"vq+rule - {b}"] = [round(float(dd), 3),
                                       float(2 * (1 - stats.norm.cdf(abs(dd) / math.sqrt(v)))) if v > 0 else 1.0]
        res[f"{model}|{field}"] = {
            "judge+rule": mt(S["judge+rule"]) if has_judge else None, "delong": tests,
            "run": rid, "n": int(len(df)), "excluded_seen": int(n0 - len(df)),
            "accuracy": round(float(1 - err.mean()), 3), "abstained": int(ab.sum()),
            "gen_nli": mt(g), "gen+rule": mt(routed(g)), "clin+rule": mt(routed(cl)),
            "vq+rule": mt(routed(vq.astype(float) + 0.5 * g)),
            "err_if_vq": round(float(err[vq].mean()), 3) if vq.any() else None,
            "err_if_not_vq": round(float(err[~vq & ~ab].mean()), 3) if (~vq & ~ab).any() else None,
        }
    with open(os.path.join(ROOT, "results", "vq_heldout.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
