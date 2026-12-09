"""Revision v2: is the value-in-quote result an artefact of the audit's extractor?

    python scripts/vq_independent_extractor.py

The value-in-quote check reuses the audit's extractor E_f, and the audit was
developed on this corpus. A reviewer can ask whether the check wins because it
shares tuned rules with the audit. Errors in RQ3 are defined against the
registry (exact match), not the audit, so the audit never grades the check; but
its rules were tuned on these reports. This script replaces E_f with a naive
extractor written from TNM / grading notation alone -- no OCR repair, no option
masking, no specimen or scale logic, nothing from src/tbv/audit.py or the
scoring normalisers -- and reruns the comparison.

Evaluated on (a) the untouched test split (as in vq_heldout.py, validation
samples excluded) and (b) the RQ3 development cells.
Writes results/vq_independent_extractor.json.
"""
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
from tbv import audit, runlog, scoring  # noqa: E402
import revision_analysis as ra  # noqa: E402
import vq_heldout as vh  # noqa: E402

# ---------------- naive extractor ----------------
_T = re.compile(r"(?<![A-Za-z0-9])[ycrapm]{0,3}T\s?(is|[0-4X])\s?([a-d])?(?![A-Za-z0-9])")


def _t_vals(text):
    return {(m.group(1).lower(), (m.group(2) or "").lower()) for m in _T.finditer(text or "")}


def naive_t(quote, pred):
    p = _t_vals(" " + str(pred).replace("p", "").replace("y", "") + " ")
    if not p:
        return False
    q = _t_vals(quote)
    # quote must state the same category; a predicted substage must also match
    return any(qc == pc and (not ps or qs == ps) for pc, ps in p for qc, qs in q)


_ROMAN = {"i": "1", "ii": "2", "iii": "3", "iv": "4"}
_G_NUM = re.compile(r"\b(?:G|grade)\s?(I{1,3}V?|IV|[1-4])\b", re.IGNORECASE)
_G_WORD = [(re.compile(r"\bwell[\s-]+differentiated|\blow[\s-]+grade", re.I), "1"),
           (re.compile(r"\bmoderately[\s-]+differentiated|\bintermediate[\s-]+grade", re.I), "2"),
           (re.compile(r"\bpoorly[\s-]+differentiated|\bhigh[\s-]+grade", re.I), "3"),
           (re.compile(r"\bundifferentiated", re.I), "4")]


def _g_vals(text):
    out = {_ROMAN.get(m.group(1).lower(), m.group(1)) for m in _G_NUM.finditer(text or "")}
    out |= {v for rx, v in _G_WORD if rx.search(text or "")}
    bare = re.fullmatch(r"\s*(I{1,3}V?|IV|[1-4])\s*", text or "", re.I)  # answer given as "III"
    if bare:
        out.add(_ROMAN.get(bare.group(1).lower(), bare.group(1)))
    return out


def naive_grade(quote, pred):
    p = _g_vals(str(pred))
    return bool(p) and bool(p & _g_vals(quote))


_STOP = {"with", "and", "the", "nos", "type", "features", "variant", "of", "not", "otherwise", "specified"}


def naive_hist(quote, pred):
    words = [w for w in re.findall(r"[a-z]+", str(pred).lower()) if len(w) > 3 and w not in _STOP]
    q = (quote or "").lower()
    return bool(words) and all(w in q for w in words)


NAIVE = {"t": naive_t, "grade": naive_grade, "histology": naive_hist}


# ---------------- evaluation ----------------
def evaluate(df, field):
    ab = df.abstained.astype(bool).values
    err = df.is_error.values.astype(bool)
    ev = df.evidence.fillna("").astype(str).values
    pr = df.predicted.astype(str).values
    vq = np.array([False if a else bool(audit.value_supported(e, p, field)) for e, p, a in zip(ev, pr, ab)])
    nv = np.array([False if a else bool(NAIVE[field](e, p)) for e, p, a in zip(ev, pr, ab)])
    g = df.nli_general.fillna(.5).values.astype(float)

    def routed(s):
        s = s.copy()
        s[ab] = -10.0
        return s
    S = {"gen+rule": routed(g), "vq+rule": routed(vq + 0.5 * g), "vq_naive+rule": routed(nv + 0.5 * g)}
    if "judge_score" in df and df.judge_score.notna().any():
        S["judge+rule"] = routed(df.judge_score.fillna(.5).values.astype(float))
    res = {}
    for k, s in S.items():
        d = scoring.errors_caught_at_fpr(s, err)
        res[k] = [round(float(d.auroc), 3), round(float(d.recall_at_fpr[0.10]), 3)]
    K = list(S)
    M = np.vstack([-S[k] for k in K])
    auc, cov = ra.delong(M[:, err], M[:, ~err])
    tests = {}
    for b in [k for k in K if k != "vq_naive+rule"]:
        i, j = K.index("vq_naive+rule"), K.index(b)
        dd = auc[i] - auc[j]
        v = cov[i, i] + cov[j, j] - 2 * cov[i, j]
        tests[f"vq_naive - {b}"] = [round(float(dd), 3),
                                    float(2 * (1 - stats.norm.cdf(abs(dd) / math.sqrt(v)))) if v > 0 else 1.0]
    ans = ~ab
    res.update(n=int(len(df)), errors=int(err.sum()), delong=tests,
               agree_naive_audit=round(float((vq[ans] == nv[ans]).mean()), 3),
               vq_rate=round(float(vq[ans].mean()), 3), naive_rate=round(float(nv[ans].mean()), 3),
               err_if_naive=round(float(err[nv].mean()), 3) if nv.any() else None,
               err_if_not_naive=round(float(err[~nv & ans].mean()), 3) if (~nv & ans).any() else None)
    return res


def main():
    seen = set()
    for f in vh.SEEN_FILES:
        p = os.path.join(vh.A, f)
        if os.path.exists(p):
            seen |= set(pd.read_csv(p).barcode)
    out = {"test_split": {}, "rq3_cells": {}}
    for (model, field), rid in sorted(vh.test_checker_runs().items()):
        df = pd.DataFrame(runlog.load_records(rid))
        df = df[~df.barcode.isin(seen)].reset_index(drop=True)
        out["test_split"][f"{model}|{field}"] = evaluate(df, field)
    for (m, f, c), df in sorted(ra.checker_runs().items()):
        out["rq3_cells"][f"{m}|{f}|{c}"] = evaluate(df.reset_index(drop=True), f)
    with open(os.path.join(ROOT, "results", "vq_independent_extractor.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for part, d in out.items():
        print("==", part)
        for k, r in d.items():
            print(f"{k:42s} n={r['n']:3d} agree={r['agree_naive_audit']:.3f} "
                  + " ".join(f"{s}={r[s]}" for s in ("gen+rule", "vq+rule", "vq_naive+rule", "judge+rule") if s in r)
                  + "  " + " ".join(f"{t}:{v[0]:+.3f}(p={v[1]:.3g})" for t, v in r["delong"].items()))


if __name__ == "__main__":
    main()
