"""Score human verdicts from human_review.html against the audit and the model reviewers.

    python scripts/score_human_review.py runs/_audit/human_review_XX.csv [more.csv ...]

For each reviewer CSV:
  Part A (release labels): agreement with the released status (stated or
    ambiguous = supported), with the first and second Claude reviewers and with
    qwen3:14b, as raw agreement and Cohen's kappa, binary and four-way.
  Part B (error attribution): agreement with the audit's group, the two
    Claude reviewers and qwen3:14b; and the registry share among errors as the
    human sees it, beside the audit's.
With two or more human CSVs, inter-human agreement is reported as well.
Writes runs/_audit/human_review_summary.json.
"""
import itertools
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import second_reviewer as sr  # noqa: E402

A = os.path.join(ROOT, "runs", "_audit")
SUP = {"stated", "ambiguous", "named"}
# The released labels mark histology term_present / term_absent, not named / not_named.
REL_SUP = {"stated", "ambiguous", "term_present"}
REL_4WAY = {"term_present": "named", "term_absent": "not_named"}


def jl(name, col, new):
    p = os.path.join(A, name)
    if not os.path.exists(p):
        return None
    d = pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8") if l.strip()])
    return d[["n", col]].rename(columns={col: new})


def stats(a, b):
    m = a.notna() & b.notna() & (a != "") & (b != "")
    if not m.any():
        return None
    return {"n": int(m.sum()), "agree": round(float((a[m] == b[m]).mean()), 3),
            "kappa": round(float(sr.kappa(a[m], b[m])), 3)}


def score_one(h):
    out = {}
    a = h[h.part == "A"].merge(pd.read_csv(os.path.join(A, "release_val2_scored.csv")), on="n")
    for extra in (jl("second_reviewer_release2.jsonl", "status", "claude2"),
                  jl("open_reviewer_release2_qwen3_14b.jsonl", "status", "qwen")):
        if extra is not None:
            a = a.merge(extra, on="n", how="left")
    a["human_sup"] = a.verdict.isin(SUP)
    resA = {"answered": int((a.verdict != "").sum())}
    resA["binary_vs_release"] = stats(a.human_sup, a.status.isin(REL_SUP))
    resA["fourway_vs_release"] = stats(a.verdict, a.status.replace(REL_4WAY))
    resA["binary_vs_claude1"] = stats(a.human_sup, a.reviewer_status.isin(SUP))
    if "claude2" in a:
        resA["binary_vs_claude2"] = stats(a.human_sup, a.claude2.isin(SUP))
    if "qwen" in a:
        resA["binary_vs_qwen3_14b"] = stats(a.human_sup, a.qwen.isin(SUP))
    gt = a[a.field != "histology"]
    resA["gradeT_binary_vs_release"] = stats(gt.human_sup, gt.status.isin({"stated", "ambiguous"}))
    out["A_release_labels"] = resA

    b = h[h.part == "B"].merge(pd.read_csv(os.path.join(A, "validation2_scored.csv")), on="n")
    for extra in (jl("second_reviewer.jsonl", "group", "claude2"),
                  jl("open_reviewer_errors_qwen3_14b.jsonl", "group", "qwen")):
        if extra is not None:
            b = b.merge(extra, on="n", how="left")
    resB = {"answered": int((b.verdict != "").sum())}
    for col, name in (("group_machine", "audit"), ("group_reviewer", "claude1"),
                      ("claude2", "claude2"), ("qwen", "qwen3_14b")):
        if col in b:
            resB[f"vs_{name}"] = stats(b.verdict, b[col])
    resB["human_counts"] = b.verdict.value_counts().to_dict()
    resB["audit_counts"] = b.group_machine.value_counts().to_dict()
    resB["crosstab_human_vs_audit"] = pd.crosstab(b.verdict, b.group_machine).to_dict()
    out["B_error_attribution"] = resB
    return out


def main(paths):
    hs = {}
    for p in paths:
        h = pd.read_csv(p, dtype=str).fillna("")
        h["n"] = h.n.astype(int)
        who = (h.reviewer.iloc[0] or os.path.basename(p)) if len(h) else os.path.basename(p)
        hs[who] = h
    res = {who: score_one(h) for who, h in hs.items()}
    if len(hs) > 1:
        res["_inter_human"] = {}
        for (w1, h1), (w2, h2) in itertools.combinations(hs.items(), 2):
            m = h1.merge(h2, on=["part", "n"], suffixes=("_1", "_2"))
            for part in ("A", "B"):
                mm = m[m.part == part]
                res["_inter_human"][f"{w1}~{w2}|{part}"] = stats(mm.verdict_1, mm.verdict_2)
    with open(os.path.join(A, "human_review_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
