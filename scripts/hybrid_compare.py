"""Hybrid BM25 + MedCPT retriever against BM25, with both models, on identical reports.

    python scripts/hybrid_compare.py

For each TCGA validation cell (model x field) and each prostatectomy field, this
pairs the retrieve-cite run with the hybrid retriever (k=3, and k=5 where run)
against the BM25 retrieve-cite run and the full-report cite run on the same
reports. Reports raw and label-supported accuracy, the paired difference and the
exact McNemar p-value, and the share of records whose retrieved context still
states the label. Writes results/hybrid_compare.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
from tbv import audit, data, runlog  # noqa: E402
import revision_analysis as ra  # noqa: E402

TAGS = {"qwen3:8b": "qwen3_8b", "llama3.1:8b": "llama3.1_8b"}


def latest(name):
    runs = [m for m in runlog.list_runs() if m["name"] == name and m.get("status") == "complete"]
    return pd.DataFrame(runlog.load_records(runs[-1]["run_id"])) if runs else None


def supported(text, gold, field):
    if not isinstance(gold, str) or gold == "not stated":
        return False
    if field == "histology":
        return bool(audit.histology_terms_present(text, gold))
    return bool(audit.value_supported(text, gold, field))


def paired(a, b):
    """a, b: boolean Series indexed by barcode. Returns diff and McNemar p on the
    common reports."""
    common = a.index.intersection(b.index)
    x, y = a.loc[common].values.astype(int), b.loc[common].values.astype(int)
    n01, n10, p = ra.mcnemar(x, y)
    return {"n": int(len(common)), "diff": round(float(x.mean() - y.mean()), 3),
            "a_better": n01, "b_better": n10, "p_mcnemar": float(p)}


def cell(runs, text, field):
    """runs: name -> DataFrame. Returns accuracy per run and paired contrasts."""
    ok = {k: d.set_index("barcode").exact_match.astype(bool) for k, d in runs.items() if d is not None}
    if "hybrid" not in ok:
        return None
    gold = runs["hybrid"].set_index("barcode").gold
    sup = pd.Series({b: supported(text.get(b, ""), g, field) for b, g in gold.items()})
    out = {"n": int(len(gold)), "n_supported": int(sup.sum())}
    for k, s in ok.items():
        s = s.loc[s.index.intersection(gold.index)]
        out[k] = {"acc": round(float(s.mean()), 3),
                  "acc_supported": round(float(s[sup.reindex(s.index).fillna(False)].mean()), 3)
                  if sup.any() else None}
    for a, b in (("hybrid", "bm25"), ("hybrid", "cite"), ("bm25", "cite"),
                 ("hybrid_k5", "bm25"), ("hybrid_k5", "hybrid"), ("hybrid_k5", "cite")):
        if a in ok and b in ok:
            out[f"{a}-{b}"] = paired(ok[a], ok[b])
            s_idx = sup[sup].index
            out[f"{a}-{b}"]["supported"] = paired(ok[a].loc[ok[a].index.intersection(s_idx)],
                                                  ok[b].loc[ok[b].index.intersection(s_idx)])
    return out


def main():
    res = {"tcga": {}, "prad": {}}
    tcga_text = data.load().set_index("barcode").text.to_dict()
    ex = ra.extraction_runs()
    for model, tag in TAGS.items():
        for f in ("t", "grade", "histology"):
            runs = {"bm25": ex.get((model, f, "retrieve_cite")),
                    "cite": ex.get((model, f, "cite")),
                    "hybrid": latest(f"{f}-retrieve_cite-{tag}-think_off-hybrid"),
                    "hybrid_k5": latest(f"{f}-retrieve_cite-{tag}-think_off-hybrid-k5")}
            c = cell(runs, tcga_text, f)
            if c:
                res["tcga"][f"{model}|{f}"] = c
    prad_text = data.load_prad().set_index("barcode").text.to_dict()
    for model, tag in TAGS.items():
        for f in ("t", "grade_group"):
            runs = {"bm25": latest(f"prad-{f}-retrieve_cite-{tag}-think_off"),
                    "cite": latest(f"prad-{f}-cite-{tag}-think_off"),
                    "hybrid": latest(f"prad-{f}-retrieve_cite-{tag}-think_off-hybrid")}
            c = cell(runs, prad_text, f)
            if c:
                res["prad"][f"{model}|{f}"] = c
    with open(os.path.join(ROOT, "results", "hybrid_compare.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    for ds, cells in res.items():
        for k, c in cells.items():
            line = [f"{ds} {k}"] + [f"{r}={c[r]['acc']}/{c[r]['acc_supported']}"
                                    for r in ("cite", "bm25", "hybrid", "hybrid_k5") if r in c]
            line += [f"{p}:{c[p]['diff']:+.3f} p={c[p]['p_mcnemar']:.2g}"
                     for p in ("hybrid-bm25", "hybrid-cite", "hybrid_k5-cite") if p in c]
            print("  ".join(line))


if __name__ == "__main__":
    main()
