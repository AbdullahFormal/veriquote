"""Does it matter where in the report the label is written? (RQ2)

    python scripts/position_analysis.py

1. Accuracy by the relative position of the first stated occurrence of the
   registry value (thirds of the report), per field and condition, both models,
   records whose label is stated (audit offsets).
2. For T under retrieve-cite: was the chunk holding the stated category among
   the retrieved chunks, and how does accuracy depend on that?

Writes results/position_analysis.json.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import make_figures as mf  # noqa: E402
from tbv import runlog  # noqa: E402
from tbv.chunking import split_report  # noqa: E402


def third(p):
    return "first" if p < 1 / 3 else "middle" if p < 2 / 3 else "last"


def main():
    rep = pd.read_csv(os.path.join(ROOT, "data", "raw", "TCGA_Reports.csv"))
    rep["barcode"] = rep.patient_filename.str.split(".").str[0]
    text = dict(zip(rep.barcode, rep.text))
    lab = pd.read_csv(os.path.join(ROOT, "release", "label_audit", "label_audit.csv"))
    lab = lab[(lab.status == "stated") & lab.evidence_spans.notna()].copy()
    lab["offs"] = lab.evidence_spans.map(lambda s: [int(a) for a in re.findall(r"@(\d+)-", str(s))])
    lab["bin"] = [third(o[0] / max(1, n)) for o, n in zip(lab.offs, lab.report_chars)]

    rows = []
    for d in mf.runs("extract"):
        rid = os.path.basename(d)
        cfg = json.load(open(os.path.join(d, "manifest.json"))).get("config", {})
        if cfg.get("chunk_target", 700) != 700 or rid.startswith("20261125"):
            continue
        try:
            df = pd.DataFrame(runlog.load_records(rid))
        except Exception:
            continue
        if len(df) != 500 or df.split.iloc[0] != "val":
            continue
        rows.append(df[["barcode", "field", "condition", "model", "exact_match"]])
    r = pd.concat(rows).merge(lab[["barcode", "field", "bin"]], on=["barcode", "field"])
    acc = r.groupby(["field", "condition", "bin"]).exact_match.agg(["mean", "size"])
    out = {"accuracy_by_position": {"|".join(k): [round(float(v["mean"]), 3), int(v["size"])] for k, v in acc.iterrows()}}

    lt = lab[lab.field == "t"].set_index("barcode")
    cr = mf.checker_runs()
    hits = []
    for m in ("qwen3:8b", "llama3.1:8b"):
        for _, x in cr[(m, "t", "retrieve_cite")].iterrows():
            if x.barcode not in lt.index:
                continue
            L = lt.loc[x.barcode]
            got = [c for c in split_report(text[x.barcode]) if c.index in set(x.retrieved_chunks)]
            hits.append(dict(bin=L.bin, hit=any(c.start <= o < c.end for o in L.offs for c in got),
                             ok=bool(x.exact_match)))
    h = pd.DataFrame(hits)
    out["t_retrieval_hit_by_position"] = {b: {"hit_rate": round(float(g.hit.mean()), 3), "accuracy": round(float(g.ok.mean()), 3),
                                              "n": int(len(g))} for b, g in h.groupby("bin")}
    out["t_accuracy_by_hit"] = {str(k): {"accuracy": round(float(g.ok.mean()), 3), "n": int(len(g))} for k, g in h.groupby("hit")}
    with open(os.path.join(ROOT, "results", "position_analysis.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
