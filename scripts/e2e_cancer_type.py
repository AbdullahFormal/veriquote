"""Leave-one-cancer-type-out evaluation of the verify-and-route procedure.

    python scripts/e2e_cancer_type.py

The end-to-end evaluation (e2e_heldout.py) holds out reports and institutions.
This holds out the cancer type as well: for each TCGA project P, every
recipe's threshold is fixed on the validation cells *excluding project P* and
applied to the untouched test-split reports *of project P*. Flags are pooled
over all held-out projects, so the pooled false-alarm rate and recall are what
a deployment would get on a cancer type it was never tuned on. Per-project
AUROC (projects with at least 10 errors and 10 correct records) shows the
spread across report styles.

Writes results/e2e_cancer_type.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
from tbv import runlog, scoring  # noqa: E402
import revision_analysis as ra  # noqa: E402
import vq_heldout as vh  # noqa: E402
import e2e_heldout as eh  # noqa: E402

FPR = 0.10
KEEP = ("rule", "clin+rule", "gen+rule", "alg1", "judge+rule")


def main():
    val = {(m, f): d.reset_index(drop=True) for (m, f, c), d in ra.checker_runs().items() if c == "cite"}
    seen = set()
    for f in vh.SEEN_FILES:
        p = os.path.join(vh.A, f)
        if os.path.exists(p):
            seen |= set(pd.read_csv(p).barcode)
    res = {}
    for (model, field), rid in sorted(vh.test_checker_runs().items()):
        test = pd.DataFrame(runlog.load_records(rid))
        if "judge_score" not in test or test.judge_score.isna().all():
            continue
        test = test[~test.barcode.isin(seen)].reset_index(drop=True)
        vdf = val[(model, field)]
        R_t, R_v = eh.recipes(test, field), eh.recipes(vdf, field)
        err_t = test.is_error.values.astype(bool)
        err_v = vdf.is_error.values.astype(bool)
        proj_t, proj_v = test.project_id.values, vdf.project_id.values
        cell = {"n": int(len(test)), "projects": int(len(set(proj_t))),
                "projects_unseen_in_val": int(len(set(proj_t) - set(proj_v))), "recipes": {}}
        for name in KEEP:
            s_t, s_v = R_t[name][0], R_v[name][0]
            flag = np.zeros(len(test), bool)
            for p in sorted(set(proj_t)):
                mv = proj_v != p
                t = scoring.errors_caught_at_fpr(s_v[mv], err_v[mv], fprs=(FPR,)).threshold_at_fpr[FPR]
                mt = proj_t == p
                flag[mt] = s_t[mt] <= t
            per = []
            for p in sorted(set(proj_t)):
                mt = proj_t == p
                e = err_t[mt]
                if e.sum() >= 10 and (~e).sum() >= 10:
                    per.append(float(scoring.errors_caught_at_fpr(s_t[mt], e, fprs=(FPR,)).auroc))
            cell["recipes"][name] = {
                "fpr": round(float(flag[~err_t].mean()), 3),
                "recall": round(float(flag[err_t].mean()), 3),
                "flagged": round(float(flag.mean()), 3),
                "accepted_accuracy": round(float((~err_t[~flag]).mean()), 3) if (~flag).any() else None,
                "auroc_per_project": {"k": len(per),
                                      "median": round(float(np.median(per)), 3) if per else None,
                                      "min": round(float(np.min(per)), 3) if per else None,
                                      "max": round(float(np.max(per)), 3) if per else None},
            }
        cell["accuracy"] = round(float(1 - err_t.mean()), 3)
        res[f"{model}|{field}"] = cell
        print(model, field, cell["projects"], "projects;",
              {k: (v["fpr"], v["recall"], v["accepted_accuracy"], v["auroc_per_project"]["median"])
               for k, v in cell["recipes"].items()})
    with open(os.path.join(ROOT, "results", "e2e_cancer_type.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
