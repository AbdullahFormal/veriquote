"""Verify-then-revise: use the value-in-quote check as feedback, not just a filter.

    python scripts/revise_extraction.py --run <cite extraction run_id>
    python scripts/revise_extraction.py --score

For every answered record whose quote does not state the answered value
(`audit.value_supported` on the quote), the model gets one follow-up turn in
the same conversation:

    Your quote does not state the value you gave ("T3"). Answer again from the
    report: give the <field> only if the report states it, and quote the text
    that states it. If the report does not state it, answer "not stated".

Records that pass the check are kept unchanged. The question is whether the
loop removes the T over-staging of RQ5 (values inferred despite the
instruction not to) and what it costs in accuracy against the registry, which
often holds exactly such derived values.

Output: results/revise/<run_id>.jsonl (one row per source record) and, with
--score, results/revise_summary.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tbv import audit, backend, prompts, runlog, schema, scoring  # noqa: E402

OUT = ROOT / "results" / "revise"
FIELD = {"t": "pathologic T category", "grade": "histologic grade", "histology": "histologic type"}


def run(rid: str):
    m = next(x for x in runlog.list_runs() if x["run_id"] == rid)
    cfg = m["config"]
    field, model = cfg["field"], cfg["model"]
    recs = runlog.load_records(rid)
    rep = pd.read_csv(ROOT / "data" / "raw" / "TCGA_Reports.csv")
    rep["barcode"] = rep.patient_filename.str.split(".").str[0]
    text = dict(zip(rep.barcode, rep.text))
    js = schema.json_schema(True)
    client = backend.Ollama(model, seed=cfg.get("seed", 0), think=False)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{rid}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["barcode"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    n_rev = 0
    for r in recs:
        if r["barcode"] in done:
            continue
        value, ev = r.get("predicted"), r.get("evidence") or ""
        passes = (not r.get("abstained")) and bool(audit.value_supported(str(ev), str(value), field))
        row = {"barcode": r["barcode"], "field": field, "model": model, "gold": r["gold"],
               "orig_value": value, "orig_evidence": ev, "orig_correct": bool(r["exact_match"]),
               "abstained": bool(r.get("abstained")), "passes": passes, "revised": False,
               "value": value, "evidence": ev}
        if not r.get("abstained") and not passes:
            system, user = prompts.build(field, text[r["barcode"]], prompts.CITE)
            feedback = (f'Your quote does not state the value you gave ("{value}"). Answer again from the '
                        f"report: give the {FIELD[field]} only if the report states it, and quote the text "
                        f'that states it. If the report does not state it, answer "{schema.NOT_STATED}".')
            payload = {"model": model, "stream": False, "format": js, "think": False,
                       "options": {"temperature": 0.0, "seed": cfg.get("seed", 0), "num_ctx": backend.NUM_CTX,
                                   "num_predict": backend.NUM_PREDICT},
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                                    {"role": "assistant", "content": json.dumps({"value": value, "evidence": ev})},
                                    {"role": "user", "content": feedback}]}
            resp = backend._post("/api/chat", payload, timeout=300)
            try:
                obj = json.loads(resp.get("message", {}).get("content", "") or "{}")
            except json.JSONDecodeError:
                obj = {}
            row.update(revised=True, value=obj.get("value"), evidence=obj.get("evidence") or "")
            n_rev += 1
        row["correct"] = bool(scoring.match(row["value"], row["gold"], field))
        row["final_abstained"] = scoring.normalize(row["value"]) == scoring.normalize(schema.NOT_STATED)
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
    print(f"{rid}: {n_rev} revised", flush=True)


def tnum(x):
    m = re.match(r"t(\d)", scoring.normalize_tnm(str(x)).replace("tl", "t1"))
    return int(m.group(1)) if m else None


def score():
    lab = pd.read_csv(ROOT / "release" / "label_audit" / "label_audit.csv")
    res = {}
    for f in sorted(OUT.glob("*.jsonl")):
        d = pd.DataFrame([json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()])
        field = d.field.iloc[0]
        st = d.barcode.map(lab[lab.field == field].set_index("barcode").status).fillna("absent")
        sup = st.isin(["stated", "ambiguous", "term_present"]).values
        rv = d[d.revised]
        r = {"n": int(len(d)), "revised": int(len(rv)),
             "acc_before": round(float(d.orig_correct.mean()), 3), "acc_after": round(float(d.correct.mean()), 3),
             "acc_supported_before": round(float(d.orig_correct[sup].mean()), 3),
             "acc_supported_after": round(float(d.correct[sup].mean()), 3),
             "abstain_before": round(float(d.abstained.mean()), 3), "abstain_after": round(float(d.final_abstained.mean()), 3),
             "revised_to_not_stated": int(rv.final_abstained.sum()),
             "revised_wrong_to_right": int((~rv.orig_correct & rv.correct).sum()),
             "revised_right_to_wrong": int((rv.orig_correct & ~rv.correct).sum()),
             # precision of answered values against the registry
             "answered_acc_before": round(float(d.orig_correct[~d.abstained].mean()), 3),
             "answered_acc_after": round(float(d.correct[~d.final_abstained].mean()), 3)}
        if field == "t":
            for tag, col in (("before", "orig_value"), ("after", "value")):
                g, p = d.gold.map(tnum), d[col].map(tnum)
                ok = g.notna() & p.notna()
                r[f"over_{tag}"] = int((p[ok] > g[ok]).sum())
                r[f"under_{tag}"] = int((p[ok] < g[ok]).sum())
        res[f.stem] = r
    (ROOT / "results" / "revise_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    score() if a.score else run(a.run)
