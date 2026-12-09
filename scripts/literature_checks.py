"""Analyses suggested by the related work, run on existing outputs.

    python scripts/literature_checks.py

1. Report format (McPhaul et al. 2026: narrative reports err 4.2x as often as
   synoptic). Error rate, label absence and registry share by format, with a
   logistic model holding TCGA project, model and condition fixed and standard
   errors clustered by report.
2. Direction of T errors (McPhaul et al.: T false negatives outnumber false
   positives 11 to 1). Over- vs under-staging by error class.
3. Verifier as label triage (Aguirre-Chavez et al. 2026: uncertainty tracks
   extraction failure but not discordance). Among errors where the model gave
   an answer, how well does a checker's "supported" score pick out the ones the
   audit attributes to the registry? Bootstrap CIs over reports.
4. Ranking reversal (Northcutt et al. 2021: noisy test labels flip rankings).
   Raw vs label-supported accuracy for the frontier comparison.

Writes results/literature_checks.json.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import make_figures as mf  # noqa: E402
from tbv import runlog  # noqa: E402

REG = {"registry_contradicts_text", "abstained_label_absent", "ambiguous_multiple"}
# A report counts as synoptic if it carries a structured template: an explicit
# synoptic/checklist header, or two or more "Field: value" template lines.
SYN_HEADER = re.compile(r"synoptic|checklist|case summary|cancer staging summary|pathologic parameters", re.I)
SYN_FIELD = re.compile(r"(?:tumou?r site|histologic(?:al)? type|histologic(?:al)? grade|tumou?r size|"
                       r"margins?|lymph[- ]vascular invasion|primary tumou?r \(pT\)|specimen type|procedure)\s*:", re.I)


def is_synoptic(t: str) -> bool:
    t = str(t)
    return bool(SYN_HEADER.search(t)) or len(SYN_FIELD.findall(t)) >= 3


def boot_auc(y, s, groups, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    out = []
    for _ in range(n):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if y[ii].min() != y[ii].max():
            out.append(roc_auc_score(y[ii], s[ii]))
    return [round(float(x), 3) for x in np.percentile(out, [2.5, 97.5])]


def main():
    res = {}
    rep = pd.read_csv(ROOT / "data" / "raw" / "TCGA_Reports.csv")
    rep["barcode"] = rep.patient_filename.str.split(".").str[0]
    rep["synoptic"] = rep.text.map(is_synoptic)
    fmt = rep[["barcode", "synoptic"]]

    # ---- 1. format
    cr = mf.checker_runs()
    rows = pd.concat([df.assign(model=m, field=f, condition=c)[["barcode", "project_id", "model", "field", "condition", "is_error"]]
                      for (m, f, c), df in cr.items()]).merge(fmt, on="barcode")
    rows["err"] = rows.is_error.astype(int)
    rows["syn"] = rows.synoptic.astype(int)
    lab = pd.read_csv(ROOT / "release" / "label_audit" / "label_audit.csv")
    lab = lab[lab.in_study_cohort == 1].merge(fmt, on="barcode")
    lab["not_sup"] = (~lab.status.isin(["stated", "ambiguous", "term_present"])).astype(int)
    lab["syn"] = lab.synoptic.astype(int)
    audit = pd.read_csv(ROOT / "runs" / "_audit" / "audit_v2.csv").merge(fmt, on="barcode")
    audit["reg"] = audit.mechanical_class.isin(REG)
    f1 = {}
    for f in ["t", "grade", "histology"]:
        g = rows[rows.field == f]
        m = smf.glm("err ~ syn + C(project_id) + C(model) + C(condition)", data=g,
                    family=__import__("statsmodels.api").api.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(g.barcode)[0]})
        lo, hi = np.exp(m.conf_int().loc["syn"])
        l = lab[lab.field == f]
        ml = smf.glm("not_sup ~ syn + C(project)", data=l,
                     family=__import__("statsmodels.api").api.families.Binomial()).fit()
        llo, lhi = np.exp(ml.conf_int().loc["syn"])
        a = audit[audit.field == f]
        f1[f] = {
            "share_synoptic_reports": round(float(l.syn.mean()), 3),
            "error_rate_narrative": round(float(g[g.syn == 0].err.mean()), 3),
            "error_rate_synoptic": round(float(g[g.syn == 1].err.mean()), 3),
            "error_odds_ratio_synoptic_adj": [round(float(np.exp(m.params["syn"])), 2), round(float(lo), 2), round(float(hi), 2)],
            "label_not_supported_narrative": round(float(l[l.syn == 0].not_sup.mean()), 3),
            "label_not_supported_synoptic": round(float(l[l.syn == 1].not_sup.mean()), 3),
            "label_not_supported_or_adj": [round(float(np.exp(ml.params["syn"])), 2), round(float(llo), 2), round(float(lhi), 2)],
            "registry_share_of_errors_narrative": round(float(a[~a.synoptic].reg.mean()), 3),
            "registry_share_of_errors_synoptic": round(float(a[a.synoptic].reg.mean()), 3),
            "n_errors_narrative": int((~a.synoptic).sum()), "n_errors_synoptic": int(a.synoptic.sum()),
        }
    res["format"] = f1

    # ---- 2. direction of T errors
    from tbv import scoring
    num = lambda x: (lambda m: int(m.group(1)) if m else None)(
        re.match(r"t(\d)", scoring.normalize_tnm(str(x)).replace("tl", "t1").replace("to", "t0")))
    t = audit[audit.field == "t"].copy()
    t["g"], t["p"] = t.gold.map(num), t.predicted.map(num)
    w = t[t.g.notna() & t.p.notna()]
    sign = np.sign(w.p - w.g)
    res["t_direction"] = {
        "abstained": int(t.abstained.astype(bool).sum()), "wrong_value": int(len(w)),
        "over": int((sign > 0).sum()), "under": int((sign < 0).sum()), "substage_only": int((sign == 0).sum()),
        "by_class": {c: {"over": int((sign[w.mechanical_class == c] > 0).sum()),
                         "under": int((sign[w.mechanical_class == c] < 0).sum()),
                         "substage": int((sign[w.mechanical_class == c] == 0).sum())}
                     for c in w.mechanical_class.unique()},
    }
    # in derived cases, is the over-call concentrated in a gold category?
    dv = w[w.mechanical_class == "derived_from_prose"]
    res["t_direction"]["derived_by_gold"] = {str(int(k)): {"n": int(len(v)), "over": int((v.p > v.g).sum())}
                                             for k, v in dv.groupby("g")}

    # ---- 3. verifier as label triage
    ans = audit[~audit.abstained.astype(bool)]
    tri = {}
    for f, g in [("all", ans)] + list(ans.groupby("field")):
        y = g.reg.values.astype(int)
        tri[f] = {"n": int(len(g)), "registry_share": round(float(y.mean()), 3)}
        for c in ["nli_general", "nli_medical", "judge_score"]:
            s = g[c].fillna(0.5).values
            tri[f][c] = [round(float(roc_auc_score(y, s)), 3)] + boot_auc(y, s, g.barcode.values)
    # operating point on T: clinical NLI >= 0.5
    gt = ans[ans.field == "t"]
    sel = gt[gt.nli_medical >= 0.5]
    tri["t_clinnli_0.5"] = {"flagged": int(len(sel)), "precision": round(float(sel.reg.mean()), 3),
                            "recall": round(float(sel.reg.sum() / max(1, gt.reg.sum())), 3)}
    res["triage"] = tri

    # ---- 4. ranking reversal (frontier comparison, T)
    labs = lab.set_index(["field", "barcode"]).status
    rr = {}
    for f in ["t", "grade"]:
        o = runlog.load_records(f"frontier-{f}-cite-claude-opus-5-5")
        bcs = [r["barcode"] for r in o]
        st = np.array([labs.get((f, b), "absent") for b in bcs])
        sup = np.isin(st, ["stated", "ambiguous"])
        acc = {"Opus 5.5": np.array([r["exact_match"] for r in o], float)}
        for rid, nm in zip(mf.FRONTIER[f], ["qwen3", "llama3.1"]):
            d = {r["barcode"]: r["exact_match"] for r in runlog.load_records(rid)}
            acc[nm] = np.array([d[b] for b in bcs], float)
        rr[f] = {nm: {"raw": round(float(a.mean()), 3), "supported": round(float(a[sup].mean()), 3)} for nm, a in acc.items()}
        # paired bootstrap: Opus minus llama, raw and supported
        rng = np.random.default_rng(1)
        diffs = {"raw": [], "supported": []}
        idx = np.arange(len(bcs))
        for _ in range(4000):
            ii = rng.choice(idx, len(idx))
            diffs["raw"].append(acc["Opus 5.5"][ii].mean() - acc["llama3.1"][ii].mean())
            jj = ii[sup[ii]]
            diffs["supported"].append(acc["Opus 5.5"][jj].mean() - acc["llama3.1"][jj].mean())
        rr[f]["opus_minus_llama_ci"] = {k: [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])] for k, v in diffs.items()}
    res["ranking"] = rr

    (ROOT / "results" / "literature_checks.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
