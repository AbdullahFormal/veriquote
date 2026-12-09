"""Does the verifier ranking depend on the 10% false-alarm budget?

    python scripts/fpr_sensitivity.py

Recomputes recall at 5%, 10% and 20% FPR for every checker (with the
abstention rule) on the untouched test split, the same records and exclusions
as vq_heldout.py, plus the full recall-FPR curve from 1% to 30% for the
figure. Writes results/fpr_sensitivity.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
from tbv import audit, runlog, scoring  # noqa: E402
import vq_heldout as vh  # noqa: E402

BUDGETS = (0.05, 0.10, 0.20)
CURVE = tuple(round(x, 2) for x in np.arange(0.01, 0.305, 0.01))


def main():
    seen = set()
    for f in vh.SEEN_FILES:
        p = os.path.join(vh.A, f)
        if os.path.exists(p):
            seen |= set(pd.read_csv(p).barcode)
    out = {}
    for (model, field), rid in sorted(vh.test_checker_runs().items()):
        df = pd.DataFrame(runlog.load_records(rid))
        df = df[~df.barcode.isin(seen)]
        ab = df.abstained.astype(bool).values
        err = df.is_error.values.astype(bool)
        vq = np.array([False if a else bool(audit.value_supported(str(e), str(p), field))
                       for e, p, a in zip(df.evidence.fillna(""), df.predicted, ab)])
        g = df.nli_general.fillna(.5).values.astype(float)
        cl = df.nli_medical.fillna(.5).values.astype(float)

        def routed(s):
            s = s.copy()
            s[ab] = -10.0
            return s
        S = {"rule": routed(np.zeros(len(df))), "gen+rule": routed(g),
             "clin+rule": routed(cl), "vq+rule": routed(vq.astype(float) + 0.5 * g)}
        if "judge_score" in df and df.judge_score.notna().any():
            S["judge+rule"] = routed(df.judge_score.fillna(.5).values.astype(float))
        cell = {"n": int(len(df)), "errors": int(err.sum())}
        for k, s in S.items():
            d = scoring.errors_caught_at_fpr(s, err, fprs=BUDGETS + CURVE)
            cell[k] = {"auroc": round(float(d.auroc), 3),
                       **{f"rec@{b:.2f}": round(float(d.recall_at_fpr[b]), 3) for b in BUDGETS},
                       "curve": [round(float(d.recall_at_fpr[b]), 3) for b in CURVE]}
        ranks = {}
        for b in BUDGETS:
            order = sorted((k for k in S if k != "rule"), key=lambda k: -cell[k][f"rec@{b:.2f}"])
            ranks[f"{b:.2f}"] = order
        cell["ranking"] = ranks
        out[f"{model}|{field}"] = cell
        print(model, field, {b: ranks[b][:2] for b in ranks}, flush=True)
    out["_curve_fprs"] = list(CURVE)
    with open(os.path.join(ROOT, "results", "fpr_sensitivity.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
