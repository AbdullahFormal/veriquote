"""Revision v2: does 'escalation adds nothing' hold with a different judge?

    python scripts/e2e_cross_judge.py

e2e_heldout.py escalates to the qwen3:8b judge, which also produced half the
extractions. Here every judge score -- on the validation cells that fix the
thresholds and on the untouched test split -- is replaced by the llama3.1:8b
judge's score from runs/_judge_cache, and the end-to-end evaluation is rerun
unchanged. Cells whose llama cache is incomplete are skipped.

Writes results/e2e_cross_judge.json.
"""
import json
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
from tbv import runlog, scoring  # noqa: E402
import e2e_heldout as eh  # noqa: E402
import revision_analysis as ra  # noqa: E402
import vq_heldout as vh  # noqa: E402

CACHE = os.path.join(ROOT, "runs", "_judge_cache")
JUDGE = "llama3.1_8b"


def extraction_id(checker_run_id):
    return re.sub(r"^\d{8}-\d{6}-checkers-", "", checker_run_id)


def swap_judge(df, checker_run_id):
    path = os.path.join(CACHE, f"{extraction_id(checker_run_id)}--{JUDGE}--think_off.jsonl")
    if not os.path.exists(path):
        return None
    sc = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
                sc[r["barcode"]] = r["score"]
            except (json.JSONDecodeError, KeyError):
                pass
    need = df[df.evidence.notna() & df.predicted.notna()].barcode
    if not set(need) <= set(sc):
        return None
    out = df.copy()
    out["judge_score"] = out.barcode.map(sc)
    return out


def main():
    val = {}
    for d in sorted(__import__("glob").glob(os.path.join(ROOT, "runs", "20261012*checkers*cite*"))):
        rid = os.path.basename(d)
        if "retrieve" in rid:
            continue
        df = ra.load(d)
        val[(df.model[0], df.field[0])] = (df, rid)
    seen = set()
    for f in vh.SEEN_FILES:
        p = os.path.join(vh.A, f)
        if os.path.exists(p):
            seen |= set(pd.read_csv(p).barcode)
    res = {}
    for (model, field), rid in sorted(vh.test_checker_runs().items()):
        test = swap_judge(pd.DataFrame(runlog.load_records(rid)), rid)
        vdf = swap_judge(*val[(model, field)])
        if test is None or vdf is None:
            print("skip (llama judge cache incomplete):", model, field)
            continue
        test = test[~test.barcode.isin(seen)].reset_index(drop=True)
        err_t, err_v = test.is_error.values.astype(bool), vdf.is_error.values.astype(bool)
        R_t, R_v = eh.recipes(test, field), eh.recipes(vdf, field)
        cell = {"n": int(len(test)), "errors": int(err_t.sum()), "judge": JUDGE, "recipes": {}}
        for name, (s, cost) in R_t.items():
            t = scoring.errors_caught_at_fpr(R_v[name][0], err_v, fprs=(eh.FPR,)).threshold_at_fpr[eh.FPR]
            d = scoring.errors_caught_at_fpr(s, err_t, fprs=(eh.FPR,))
            flag = s <= t
            cell["recipes"][name] = {
                "cost_s": round(cost, 4), "auroc": round(float(d.auroc), 3),
                "recall_oracle": round(float(d.recall_at_fpr[eh.FPR]), 3),
                "fpr_transfer": round(float(flag[~err_t].mean()), 3),
                "recall_transfer": round(float(flag[err_t].mean()), 3),
                "recall_transfer_ci": eh.bootstrap_recall(s, err_t, t),
            }
        res[f"{model}|{field}"] = cell
        r = cell["recipes"]
        print(f"{model:12s} {field:9s} " + "  ".join(
            f"{k}={r[k]['recall_transfer']:.3f}/{r[k]['fpr_transfer']:.3f}"
            for k in ("alg1", "alg1+judge@0.25", "alg1+judge@0.50", "judge+rule")))
    with open(os.path.join(ROOT, "results", "e2e_cross_judge.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
