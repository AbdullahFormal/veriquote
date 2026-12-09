"""Score a blind release-row validation sample against the release statuses.

    python scripts/score_release_validation.py [round]

Round 1 (release_val_*) was drawn for the original extractor and then used to
tune it; round 2 (release_val2_*) is a fresh sample drawn after those fixes and
is the held-out estimate. `supported` = status in {stated, ambiguous} for
grade/T and term_present for histology, the binary flag the README recommends.
Shares (Jeffreys intervals) are reweighted from the stratified sample to the study cohorts.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "runs" / "_audit"
ROUND = int(sys.argv[1]) if len(sys.argv) > 1 else 2
sfx = "" if ROUND == 1 else str(ROUND)
SUP = {"stated", "ambiguous", "term_present"}

v = pd.read_csv(A / f"release_val{sfx}_verdicts.csv")
d = (v.merge(pd.read_csv(A / f"release_val{sfx}_key.csv"), on="n")
      .merge(pd.read_csv(A / f"release_val{sfx}_sample.csv")[["n", "barcode", "field"]], on="n"))
d["rev"] = d.reviewer_status.replace({"named": "term_present", "not_named": "term_absent"})
d["agree"] = d.rev == d.status
d["rel_sup"] = d.status.isin(SUP)
d["rev_sup"] = d.rev.isin(SUP)
d["agree_bin"] = d.rel_sup == d.rev_sup
d.drop(columns=["barcode"]).to_csv(A / f"release_val{sfx}_scored.csv", index=False)

lab = pd.read_csv(ROOT / "release" / "label_audit" / "label_audit.csv")
lab = lab[lab.in_study_cohort == 1]
rng = np.random.default_rng(0)
out = {"round": ROUND, "n": int(len(d)),
       "exact": round(d.agree.mean(), 3), "binary": round(d.agree_bin.mean(), 3),
       "ppv_supported": round(d[d.rel_sup].rev_sup.mean(), 3),
       "npv_not_supported": round((~d[~d.rel_sup].rev_sup).mean(), 3),
       "ambiguous_judged_stated": int(((d.status == "ambiguous") & (d.rev == "stated")).sum()),
       "fields": {}}
for f, g in d.groupby("field"):
    w = lab[lab.field == f].status.value_counts(normalize=True)
    w = w[w.index.isin(g.status.unique())]
    w = w / w.sum()

    def reweighted(gg):
        p = gg.groupby("status").rev_sup.mean()
        e = gg.groupby("status").agree.mean()
        b = gg.groupby("status").agree_bin.mean()
        return (p * w).sum(), (e * w).sum(), (b * w).sum()

    sup, ex, bi = reweighted(g)
    # Jeffreys interval per stratum, combined by simulation: a stratum where
    # the reviewer agreed 20/20 still carries uncertainty, which a plain
    # bootstrap of that stratum would report as none.
    cnt = g.groupby("status").rev_sup.agg(["sum", "size"])
    draws = sum(w[s] * rng.beta(cnt.loc[s, "sum"] + .5, cnt.loc[s, "size"] - cnt.loc[s, "sum"] + .5, 20000)
                for s in cnt.index)
    boots = draws
    out["fields"][f] = {
        "exact": round(g.agree.mean(), 3), "binary": round(g.agree_bin.mean(), 3),
        "release_supported_share": round(float(lab[lab.field == f].status.isin(SUP).mean()), 3),
        "reviewer_supported_share": round(float(sup), 3),
        "reviewer_supported_ci": [round(float(x), 3) for x in np.percentile(boots, [2.5, 97.5])],
        "prevalence_weighted_exact": round(float(ex), 3),
        "prevalence_weighted_binary": round(float(bi), 3),
    }
    if f == "grade":
        amb = g[g.status == "ambiguous"]
        out["fields"][f]["release_ambiguous_share"] = round(float(w.get("ambiguous", 0)), 3)
        # reviewer-ambiguous rate, reweighted across all statuses
        out["fields"][f]["reviewer_ambiguous_share"] = round(float(
            (g.assign(x=g.rev == "ambiguous").groupby("status").x.mean() * w).sum()), 3)
(A / f"release_val{sfx}_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=1))
print(pd.crosstab(d.status, d.rev))
