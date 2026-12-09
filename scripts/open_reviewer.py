"""Revision v2: a reviewer from outside the Claude family.

    python scripts/open_reviewer.py --model qwen3:14b            # error-validation sample
    python scripts/open_reviewer.py --model qwen3:14b --release  # release-label sample
    python scripts/open_reviewer.py --model qwen3:14b --score

Both earlier reviewers (and the frontier model) are Claude models, so their
agreement shows reproducibility rather than independent judgement. This runs a
local open-weight model from another family over the same two 100-case samples
with the *same* system prompts and schemas as scripts/second_reviewer.py,
blind to the audit class and to the other reviewers. Resumable.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from tbv.backend import Ollama  # noqa: E402
import second_reviewer as sr  # noqa: E402

A = sr.A


def out_path(model, release):
    tag = model.replace(":", "_")
    return A / f"open_reviewer_{'release2' if release else 'errors'}_{tag}.jsonl"


def run(model, release):
    s = pd.read_csv(A / ("release_val2_sample.csv" if release else "validation2_sample.csv"))
    rep = pd.read_csv(ROOT / "data" / "raw" / "TCGA_Reports.csv")
    rep["barcode"] = rep.patient_filename.str.split(".").str[0]
    text = dict(zip(rep.barcode, rep.text))
    out = out_path(model, release)
    done = set()
    if out.exists():
        done = {json.loads(l)["n"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = s[~s.n.isin(done)]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    llm = Ollama(model, think=False, num_ctx=12288, timeout=900, num_predict=300)
    system, schema = (sr.REL_SYSTEM, sr.REL_SCHEMA) if release else (sr.SYSTEM, sr.SCHEMA)
    key = "status" if release else "group"
    allowed = schema["properties"][key]["enum"]
    for i, r in enumerate(todo.itertuples(), 1):
        if release:
            user = f"Field: {sr.FIELD[r.field]}\nRegistry value: {r.registry_value}\n\nReport:\n{text[r.barcode]}"
        else:
            user = (f"Field: {sr.FIELD[r.field]}\nRegistry value: {r.gold}\n"
                    f"Model's value: {r.predicted}\nModel's quote: {r.evidence}\n\n"
                    f"Report:\n{text[r.barcode]}")
        c = llm.generate(system, user, schema)
        obj = c.parsed or {}
        val = obj.get(key)
        if val not in allowed:
            val = "unparsed"
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"n": int(r.n), key: val, "reason": str(obj.get("reason", ""))[:300],
                                "latency_s": round(c.latency_s, 1)}) + "\n")
        if i % 10 == 0:
            print(f"  {i}/{len(todo)}", flush=True)


def score(model):
    res = {"model": model}
    # error-validation sample: three groups
    p = out_path(model, False)
    if p.exists():
        o = pd.DataFrame([json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()])
        d = pd.read_csv(A / "validation2_scored.csv").merge(o.rename(columns={"group": "open"}), on="n")
        c2 = pd.DataFrame([json.loads(l) for l in (A / "second_reviewer.jsonl").read_text(encoding="utf-8").splitlines()
                           if l.strip()]).rename(columns={"group": "claude2"})
        d = d.merge(c2[["n", "claude2"]], on="n", how="left")
        res["errors"] = {"n": int(len(d)), "unparsed": int((d.open == "unparsed").sum())}
        # group_reviewer = first Claude reviewer, claude2 = second, group_machine = the audit
        for col in ("group_reviewer", "claude2", "group_machine"):
            res["errors"][f"agree_open_vs_{col}"] = round(float((d.open == d[col]).mean()), 3)
            res["errors"][f"kappa_open_vs_{col}"] = round(float(sr.kappa(d.open, d[col])), 3)
        res["errors"]["open_counts"] = d.open.value_counts().to_dict()
        res["errors"]["crosstab_open_vs_first"] = pd.crosstab(d.open, d.group_reviewer).to_dict()
        res["errors"]["crosstab_open_vs_audit"] = pd.crosstab(d.open, d.group_machine).to_dict()
    # release sample: label statuses
    p = out_path(model, True)
    if p.exists():
        o = pd.DataFrame([json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()])
        d = pd.read_csv(A / "release_val2_scored.csv").merge(o.rename(columns={"status": "open"}), on="n")
        sup = {"stated", "ambiguous", "named"}
        gt = d[d.field != "histology"]
        res["release"] = {
            "n": int(len(d)), "unparsed": int((d.open == "unparsed").sum()),
            "agree_binary_open_vs_first": round(float((d.open.isin(sup) == d.reviewer_status.isin(sup)).mean()), 3),
            "kappa_binary_open_vs_first": round(float(sr.kappa(d.open.isin(sup), d.reviewer_status.isin(sup))), 3),
            "gradeT_binary_open_vs_release": round(float((gt.open.isin(sup) == gt.status.isin({"stated", "ambiguous"})).mean()), 3)
            if "status" in gt else None,
        }
    (A / f"open_reviewer_summary_{model.replace(':', '_')}.json").write_text(json.dumps(res, indent=1, default=str),
                                                                          encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:14b")
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    score(a.model) if a.score else run(a.model, a.release)
