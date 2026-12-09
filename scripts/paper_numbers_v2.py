"""Numbers for the paper under scorer v2 and the final audit extractor.

    python scripts/paper_numbers_v2.py

Writes results/v2_paper_numbers.json: the RQ3 table (AUROC, recall@10% per
checker and cell), calibration ranges, the error-origin table, the RQ5 class
table, the span-threshold sweep and the short-report robustness check.
"""
import json, os, sys
from collections import Counter

import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from tbv import audit, data, scoring  # noqa: E402
import revision_analysis as ra  # noqa: E402

REG = {"registry_contradicts_text", "ambiguous_multiple", "abstained_label_absent"}
out = {}

cr = ra.checker_runs()                      # qwen3-judge runs, rescored
rq3 = []
for (m, f, c), df in sorted(cr.items()):
    err = df.is_error.values.astype(bool)
    row = dict(model=m, field=f, cond=c, errors=int(err.sum()))
    for k in ra.CHECKERS:
        d = scoring.errors_caught_at_fpr(df[k].fillna(0.5).values.astype(float), err)
        row[k] = [round(d.auroc, 3), round(d.recall_at_fpr[0.10], 2)]
    rq3.append(row)
out["rq3"] = rq3

cal = pd.read_csv(os.path.join(ROOT, "results", "revision", "calibration_rq3.csv"))
out["ece_range"] = [float(cal.ece.min()), float(cal.ece.max())]
out["ece_judge_grade"] = sorted(cal[(cal.checker == "judge_score") & (cal.field == "grade")].ece.tolist())

a = pd.read_csv(os.path.join(ROOT, "runs", "_audit", "audit_v2.csv"))
a["grp"] = np.where(a.mechanical_class.isin(REG), "registry", "model")
origin = {}
for (m, f, c), df in cr.items():
    au = a[(a.model == m) & (a.field == f) & (a.condition == c)].drop_duplicates("barcode").set_index("barcode").grp
    df = df.assign(grp=df.barcode.map(au))
    corr = df[~df.is_error.astype(bool)]
    for g in ("model", "registry"):
        e = df[df.is_error.astype(bool) & (df.grp == g)]
        if len(e) < 10:
            continue
        for k in ra.CHECKERS:
            S = np.r_[-e[k].fillna(.5).values, -corr[k].fillna(.5).values]
            y = np.r_[np.ones(len(e)), np.zeros(len(corr))].astype(bool)
            auc, _ = ra.delong(S[y][None], S[~y][None])
            origin.setdefault(f"{f}|{g}|{k}", []).append(float(auc[0]))
            origin.setdefault(f"{f}|{g}|n", []).append(len(e))
out["origin"] = {k: (round(float(np.mean(v)), 3) if not k.endswith("|n") else int(sum(v) / 4))
                 for k, v in origin.items()}
for g in ("model", "registry"):
    out[f"origin_overall_{g}"] = {k: round(float(np.mean(sum([origin[f'{f}|{g}|{k}'] for f in ('t', 'grade', 'histology')], []))), 3)
                                  for k in ("nli_general", "nli_medical", "judge_score")}

out["rq5_by_field"] = {f: {k: round(100 * v / len(g), 1) for k, v in Counter(g.mechanical_class).items()} | {"n": int(len(g))}
                       for f, g in a.groupby("field")}
out["rq5_overall"] = {k: round(100 * v / len(a), 1) for k, v in Counter(a.mechanical_class).items()} | {"n": int(len(a))}
out["registry_share_by_model"] = {m: round(100 * (g.grp == "registry").mean(), 1) for m, g in a.groupby("model")}

# span-threshold sweep and short-report robustness over the same errors
df = data.load(); text = dict(zip(df.barcode, df.text))
errs = []
for (m, f, c), d in cr.items():
    for r in d.to_dict("records"):
        if r["is_error"] and r["barcode"] in text:
            errs.append({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()})
sweep = []
for th in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
    cls = [audit.classify(r, text[r["barcode"]], span_threshold=th).mechanical_class for r in errs]
    s = pd.Series(cls)
    fields = pd.Series([r["field"] for r in errs])
    sweep.append(dict(th=th, registry=round(100 * s.isin(REG).mean(), 1),
                      fab=round(100 * (s == "fabricated_evidence").mean(), 1),
                      fab_by_field={f: round(100 * (s[fields == f] == "fabricated_evidence").mean(), 1)
                                    for f in ("t", "grade", "histology")}))
out["sweep"] = sweep
cls85 = pd.Series([audit.classify(r, text[r["barcode"]]).mechanical_class for r in errs])
lens = pd.Series([len(text[r["barcode"]]) for r in errs])
out["short_reports"] = {str(L): dict(excluded=int((lens < L).sum()),
                                     registry=round(100 * cls85[lens >= L].isin(REG).mean(), 1))
                        for L in (0, 100, 200, 300, 500)}
out["n_errors"] = len(errs)
json.dump(out, open(os.path.join(ROOT, "results", "v2_paper_numbers.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("origin_overall_model", "origin_overall_registry", "rq5_overall",
                                       "registry_share_by_model", "sweep", "short_reports", "n_errors", "ece_range")}, indent=1))
