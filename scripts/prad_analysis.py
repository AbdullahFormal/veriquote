"""Second dataset: prostatectomy reports with labels taken from the text.

    python scripts/prad_analysis.py

Pre-registered in docs/PRAD-PREREGISTRATION.md. Reports, for both models:
  RQ1  accuracy per field and condition (bootstrap CI), abstentions, and the
       paired cost of a quote and of retrieval (exact McNemar);
  RQ2  every checker on the cite runs (errors against the human labels), and
       Algorithm 1 with the validation thresholds of the TCGA cells carried over
       unchanged (TCGA grade thresholds for the grade group);
  RQ3  the share of human labels that the report states (audit extractor).
Writes results/prad.json.
"""
import contextlib
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
from tbv import audit, data, runlog, scoring  # noqa: E402
import e2e_heldout as e2e  # noqa: E402
import revision_analysis as ra  # noqa: E402

e2e.CLOSED = {"t", "grade", "grade_group"}
MODELS = {"qwen3:8b": "qwen3_8b", "llama3.1:8b": "llama3.1_8b"}
FIELDS = ("t", "grade_group")
TCGA_FIELD = {"t": "t", "grade_group": "grade"}


def latest(name, checkers=False):
    runs = [m for m in runlog.list_runs() if m.get("status") == "complete" and
            (m["name"] == name if not checkers else
             (m["name"].startswith("checkers-") and m["name"].endswith(name)))]
    return runs[-1]["run_id"] if runs else None


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    b = np.random.default_rng(seed).choice(x, size=(n, len(x))).mean(1)
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


@contextlib.contextmanager
def prereg_extractor():
    """The grade-group extractor exactly as pre-registered (tick mark matched
    in upper case only), for the pre-registered analysis."""
    keep = audit._GG_TABLE_ROW
    audit._GG_TABLE_ROW = audit._GG_TABLE_ROW_PREREG
    try:
        yield
    finally:
        audit._GG_TABLE_ROW = keep


def main():
    df_all = data.load_prad()
    res = {"dataset": {"patients": int(len(df_all)),
                       "report_parts": int(df_all.n_report_parts.sum()),
                       "median_chars": int(df_all.n_chars.median())},
           "rq3_label_stated": {}, "rq1": {}, "rq2": {}}
    for f in FIELDS:
        c = df_all[df_all[f].notna() & (df_all[f] != "not stated")]
        st = [bool(audit.value_supported(t, g, f)) for t, g in zip(c.text, c[f])]
        with prereg_extractor():
            st0 = [bool(audit.value_supported(t, g, f)) for t, g in zip(c.text, c[f])]
        res["rq3_label_stated"][f] = {"n": int(len(c)), "stated": round(float(np.mean(st)), 3),
                                      "stated_prereg_extractor": round(float(np.mean(st0)), 3),
                                      "gold_not_stated": int((df_all[f] == "not stated").sum())}

    val = ra.checker_runs()
    res["rq2_prereg_extractor"] = {}
    for model, tag in MODELS.items():
        for f in FIELDS:
            recs = {}
            for cond in ("direct", "cite", "retrieve_cite"):
                rid = latest(f"prad-{f}-{cond}-{tag}-think_off")
                if rid:
                    recs[cond] = pd.DataFrame(runlog.load_records(rid)).set_index("barcode")
            if not recs:
                continue
            cell = {}
            for cond, r in recs.items():
                ok = r.exact_match.astype(bool).values
                gold_ns = (r.gold == "not stated").values
                cell[cond] = {"n": int(len(r)), "acc": round(float(ok.mean()), 3), "ci": boot(ok),
                              "abstained": int(r.abstained.sum()),
                              "correct_abstentions": int((ok & gold_ns).sum()),
                              "quote_located": round(float(r.span_score.fillna(0).ge(0.85).mean()), 3)
                              if cond != "direct" else None}
            for a, b in (("cite", "direct"), ("retrieve_cite", "direct"), ("retrieve_cite", "cite")):
                if a in recs and b in recs:
                    common = recs[a].index.intersection(recs[b].index)
                    x = recs[a].loc[common].exact_match.astype(bool).values
                    y = recs[b].loc[common].exact_match.astype(bool).values
                    cell[f"{a}-{b}"] = {"diff": round(float(x.mean() - y.mean()), 3),
                                        "p_mcnemar": float(ra.mcnemar(x, y)[2])}
            res["rq1"][f"{model}|{f}"] = cell

            for cond in ("cite", "retrieve_cite"):
                out = rq2_cell(f"prad-{f}-{cond}-{tag}-think_off", val.get((model, TCGA_FIELD[f], cond)), f)
                if out:
                    res["rq2"][f"{model}|{f}|{cond}"] = out
                if f == "grade_group":
                    with prereg_extractor():
                        out0 = rq2_cell(f"prad-{f}-{cond}-{tag}-think_off",
                                        val.get((model, TCGA_FIELD[f], cond)), f)
                    if out0:
                        res["rq2_prereg_extractor"][f"{model}|{f}|{cond}"] = out0
    with open(os.path.join(ROOT, "results", "prad.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


def rq2_cell(name, vdf, f):
    """Checkers on one prostate run, with Algorithm 1 thresholds taken from the
    TCGA validation cell of the same model, field and condition."""
    crid = latest(name, checkers=True)
    if not crid or vdf is None:
        return None
    d = pd.DataFrame(runlog.load_records(crid))
    if "judge_score" not in d:
        d["judge_score"] = np.nan
    err = d.is_error.values.astype(bool)
    R, Rv = e2e.recipes(d, f), e2e.recipes(vdf, TCGA_FIELD[f])
    err_v = vdf.is_error.values.astype(bool)
    out = {"run": crid, "n": int(len(d)), "errors": int(err.sum()),
           "accuracy": round(float(1 - err.mean()), 3), "recipes": {}}
    for name, (s, cost) in R.items():
        if name not in Rv:
            continue
        t = scoring.errors_caught_at_fpr(Rv[name][0], err_v, fprs=(0.10,)).threshold_at_fpr[0.10]
        flag = s <= t
        rec = {"val_threshold_tcga": float(t),
               "flagged_share": round(float(flag.mean()), 3),
               "fpr_transfer": round(float(flag[~err].mean()), 3) if (~err).any() else None,
               "recall_transfer": round(float(flag[err].mean()), 3) if err.any() else None,
               "accepted_accuracy": round(float((~err[~flag]).mean()), 3) if (~flag).any() else None}
        if err.sum() >= 5 and (~err).sum() >= 5:
            dd = scoring.errors_caught_at_fpr(s, err, fprs=(0.05, 0.10, 0.20))
            rec.update({"auroc": round(float(dd.auroc), 3),
                        "recall@0.10": round(float(dd.recall_at_fpr[0.10]), 3),
                        "recall@0.05": round(float(dd.recall_at_fpr[0.05]), 3),
                        "recall@0.20": round(float(dd.recall_at_fpr[0.20]), 3)})
        out["recipes"][name] = rec
    return out


if __name__ == "__main__":
    main()
