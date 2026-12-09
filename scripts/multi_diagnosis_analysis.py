"""What the multi-diagnosis exclusion hides.

    python scripts/multi_diagnosis_analysis.py

Part 1 (no model): how ambiguous the excluded cases really are. Every one has
exactly one GDC diagnosis flagged as the primary disease; the others are
recurrences, metastases or earlier cancers. We count how often diagnoses[0]
(what the headline pipeline would have used) is that record, and how often the
two disagree on the label.

Part 2 (from the tcga_multi-* cite runs): accuracy on the excluded cases, scored
against the primary-disease label and against diagnoses[0], raw and
label-supported, beside the single-diagnosis validation cells for the same
model, field and condition. Writes results/multi_diagnosis.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
from tbv import audit, data, runlog, scoring  # noqa: E402

FIELDS = {"t": "t", "grade": "grade", "histology": "primary_diagnosis"}


def supported(text, gold, field):
    if field == "histology":
        return audit.histology_terms_present(text, gold)
    return bool(audit.value_supported(text, gold, field))


def latest(name):
    runs = [m for m in runlog.list_runs() if m["name"] == name and m.get("status") == "complete"]
    return runs[-1]["run_id"] if runs else None


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(n, len(x))).mean(1)
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def boot_diff(a, b, n=4000, seed=0):
    """Mean(a) - mean(b) with a 95% percentile bootstrap CI, resampling each independently."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = rng.choice(a, size=(n, len(a))).mean(1) - rng.choice(b, size=(n, len(b))).mean(1)
    return {"diff": round(float(a.mean() - b.mean()), 3),
            "ci": [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]}


def main():
    diags = pd.read_csv(os.path.join(ROOT, "data", "processed", "tcga_multi_diagnoses.csv"))
    multi = data.load_multi()
    res = {"part1": {
        "cases": int(multi.barcode.nunique()),
        "diagnosis_rows": int(len(diags)),
        "one_primary_record_per_case": bool((diags.groupby("barcode").diagnosis_is_primary_disease.sum() == 1).all()),
        "primary_is_first": round(float(multi.primary_is_first.mean()), 3),
        "classification_of_other_records": diags[diags.diagnosis_is_primary_disease == False]  # noqa: E712
        .classification_of_tumor.value_counts().to_dict(),
        "by_project_share_excluded": {},
    }}
    labels = pd.read_csv(os.path.join(ROOT, "data", "processed", "tcga_labels.csv"))
    sh = labels.groupby("project_id").n_diagnoses.apply(lambda s: (s > 1).mean()).sort_values(ascending=False)
    res["part1"]["by_project_share_excluded"] = {k: round(float(v), 3) for k, v in sh.head(12).items()}
    for f, col in FIELDS.items():
        c = data.cohort_multi(multi, f)
        first = c[f"{col}_first"]
        lab = c[col]
        both = lab.notna() & first.notna()
        same = [scoring.match(a, b, f) for a, b in zip(lab[both], first[both])]
        res["part1"][f] = {
            "cases_with_label": int(len(c)),
            "first_record_has_label": int(first.notna().sum()),
            "first_differs_where_both": int(len(same) - sum(same)),
            "label_stated_in_report": round(float(np.mean([supported(t, g, f) for t, g in zip(c.text, lab)])), 3),
        }

    res["part2"] = {}
    single = data.load()
    for f, col in FIELDS.items():
        for model in ("qwen3_8b", "llama3.1_8b"):
            rid = latest(f"tcga_multi-{f}-cite-{model}-think_off")
            if not rid:
                continue
            df = pd.DataFrame(runlog.load_records(rid))
            m = multi.set_index("barcode")
            df["first"] = df.barcode.map(m[f"{col}_first"])
            df["text"] = df.barcode.map(m["text"])
            ok = df.exact_match.astype(bool).values
            sup = np.array([supported(t, g, f) for t, g in zip(df.text, df.gold)])
            ok_first = np.array([scoring.match(p, g, f) if isinstance(g, str) else np.nan
                                 for p, g in zip(df.predicted, df["first"])], dtype=float)
            cell = {"run": rid, "n": int(len(df)),
                    "acc_primary_label": round(float(ok.mean()), 3), "ci": boot(ok),
                    "acc_label_supported": round(float(ok[sup].mean()), 3) if sup.any() else None,
                    "n_supported": int(sup.sum()),
                    "acc_vs_first_record": round(float(np.nanmean(ok_first)), 3),
                    "n_first_has_label": int(np.isfinite(ok_first).sum()),
                    "abstained": int(df.abstained.sum())}
            # single-diagnosis validation cell, same model/field/condition, for comparison
            ref = [m2 for m2 in runlog.list_runs()
                   if m2["name"] == f"{f}-cite-{model}-think_off" and m2.get("status") == "complete"
                   and (m2.get("config") or {}).get("split") == "val" and (m2.get("config") or {}).get("n") == 500]
            if ref:
                r = pd.DataFrame(runlog.load_records(ref[0]["run_id"]))
                sm = single.set_index("barcode")
                r["text"] = r.barcode.map(sm["text"])
                rs = np.array([supported(t, g, f) for t, g in zip(r.text, r.gold)])
                rok = r.exact_match.astype(bool).values
                cell["single_dx_val"] = {"run": ref[0]["run_id"], "acc": round(float(rok.mean()), 3),
                                         "acc_label_supported": round(float(rok[rs].mean()), 3),
                                         "label_stated_share": round(float(rs.mean()), 3),
                                         "abstained": int(r.abstained.sum())}
                # Unpaired bootstrap CI for multi minus single (different reports).
                cell["diff_vs_single"] = {"raw": boot_diff(ok, rok), "supported": boot_diff(ok[sup], rok[rs])}
                # Same comparison with cancer type held fixed: multi-diagnosis
                # accuracy per project, weighted by the single-diagnosis cell's
                # project mix, over the projects present in both.
                common = sorted(set(df.project_id) & set(r.project_id))
                w = r[r.project_id.isin(common)].project_id.value_counts(normalize=True)
                pm = pd.Series(ok, index=df.index).groupby(df.project_id).mean()
                ps = pd.Series(rok, index=r.index).groupby(r.project_id).mean()
                sup_s = pd.Series(sup, index=df.index)
                pm_sup = pd.Series(ok, index=df.index)[sup_s].groupby(df.project_id[sup_s]).mean()
                rs_s = pd.Series(rs, index=r.index)
                ps_sup = pd.Series(rok, index=r.index)[rs_s].groupby(r.project_id[rs_s]).mean()
                both_sup = [p for p in common if p in pm_sup.index and p in ps_sup.index]
                ws = w.reindex(both_sup) / w.reindex(both_sup).sum()
                cell["project_adjusted"] = {
                    "projects": len(common),
                    "share_of_multi_records": round(float(df.project_id.isin(common).mean()), 3),
                    "multi_acc": round(float((pm.reindex(common) * w.reindex(common)).sum()), 3),
                    "single_acc": round(float((ps.reindex(common) * w.reindex(common)).sum()), 3),
                    "multi_acc_supported": round(float((pm_sup.reindex(both_sup) * ws).sum()), 3),
                    "single_acc_supported": round(float((ps_sup.reindex(both_sup) * ws).sum()), 3)}
            cell["label_stated_share"] = round(float(sup.mean()), 3)
            if f != "histology":
                # Reports of patients with several diagnoses more often state
                # several values (other specimens, earlier tumours).
                def several(texts, okv, supv):
                    mv = np.array([len(set(audit.stated_values(t, f))) > 1 for t in texts])
                    s = supv & mv
                    o = supv & ~mv
                    return {"several_values_share": round(float(mv[supv].mean()), 3),
                            "acc_several": round(float(okv[s].mean()), 3) if s.any() else None,
                            "acc_one_value": round(float(okv[o].mean()), 3) if o.any() else None}
                cell["by_values_stated"] = several(df.text, ok, sup)
                if "single_dx_val" in cell:
                    cell["single_dx_val"]["by_values_stated"] = several(r.text, rok, rs)
            res["part2"][f"{model}|{f}"] = cell
    with open(os.path.join(ROOT, "results", "multi_diagnosis.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
