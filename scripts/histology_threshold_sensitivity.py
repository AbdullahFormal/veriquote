"""Sensitivity of histology scoring to the 0.6 word-overlap threshold.

    python scripts/histology_threshold_sensitivity.py

`scoring.histology_match` counts an answer correct when it covers at least 60%
of the registry term's content words. This rescans the six histology validation
cells at thresholds 0.4-1.0 and reports accuracy, and agreement with the
independent ICD-O-3 code-level verdict (scripts/histology_icdo.py), which uses
no overlap threshold of this kind. Writes results/histology_threshold.json.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from tbv import scoring  # noqa: E402

# Reuse the code mapping of histology_icdo.py without running its report.
_src = open(os.path.join(ROOT, "scripts", "histology_icdo.py"), encoding="utf-8").read().split("rows = []")[0]
NS = {"__file__": os.path.join(ROOT, "scripts", "histology_icdo.py")}
exec(compile(_src, "histology_icdo.py", "exec"), NS)
TERM2CODE, code_for = NS["TERM2CODE"], NS["code_for"]

THRESH = (0.4, 0.5, 0.6, 0.7, 0.8, 1.0)


def match_at(pred, gold, t):
    p, g = scoring.normalize(pred), scoring.normalize(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    pw, gw = scoring._hist_words(p), scoring._hist_words(g)
    return bool(pw and gw) and len(pw & gw) / len(gw) >= t


def main():
    out = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", "2026*-histology-*think_off"))):
        if "checkers" in d:
            continue
        df = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "records.jsonl"), encoding="utf-8")])
        if len(df) != 500 or df.split.iloc[0] != "val":
            continue
        key = f"{df.model[0]}|{df.condition[0]}"
        if key in out:
            continue
        gc, pc = df.gold.map(TERM2CODE), df.predicted.map(code_for)
        code_ok = ((gc == pc) & pc.notna()).values
        cell = {}
        for t in THRESH:
            ok = np.array([match_at(p, g, t) for p, g in zip(df.predicted, df.gold)])
            cell[str(t)] = {"acc": round(float(ok.mean()), 3),
                            "agree_with_code": round(float((ok == code_ok).mean()), 3)}
        out[key] = cell
        print(key, {t: (v["acc"], v["agree_with_code"]) for t, v in cell.items()}, flush=True)
    with open(os.path.join(ROOT, "results", "histology_threshold.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
