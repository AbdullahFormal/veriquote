"""An independent second reviewer for the blind error-validation sample.

    CLAUDE_BIN=... python scripts/second_reviewer.py --model claude-opus-5-5
    python scripts/second_reviewer.py --score

The first reviewer's verdicts (runs/_audit/validation2_verdicts.csv) were made
by one AI reviewer, so the paper had no inter-rater agreement. This runs a
second, fresh reviewer over the same 100 cases through the Claude Code CLI
(headless, no tools, no session persistence). It sees the report, the field,
the registry value and the model's answer and quote -- never the first
reviewer's verdict or the audit's class -- and assigns each case to one of the
three groups the paper uses:

  registry  the registry, not the model, is out of step with the report
  model     the model is wrong with respect to the report
  artefact  the model's answer is the registry's value in another form

`--score` reports Cohen's kappa between the two reviewers and each reviewer's
agreement with the audit. The second reviewer is the same model family as the
first, which the paper states as a limitation.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "runs" / "_audit"
OUT = A / "second_reviewer.jsonl"
CLAUDE = os.environ.get("CLAUDE_BIN", "claude")
LIMIT_WORDS = ("usage limit", "rate limit", "limit reached", "quota")

SYSTEM = """You are auditing an information-extraction benchmark built on pathology reports.
For one report you are given: the field (T category, histologic grade, or histologic type),
the value a cancer registry recorded for it, and the value a language model extracted with a
quote it gave as evidence. Read the whole report and decide which of three groups the
disagreement belongs to:

registry - the registry, not the model, is out of step with the report. Use this when the report
  states the model's value and never the registry's; or states several competing values, the
  registry's among them; or states no value at all for the field and the model correctly said
  "not stated".
model - the model is wrong with respect to the report. Use this when the report states the
  registry's value and the model gave something else or said "not stated"; or when the report
  states no value and the model inferred one (for example a T category from tumour size) that
  differs from the registry's; or when the model's quote does not appear in the report.
artefact - there is no real disagreement: the model's answer is the registry's value written in a
  different form (for example "3/3" for G3, "moderately differentiated" for G2, "pT2a" for T2a).

Judge only from the report text. Grades of other scales (Gleason, nuclear grade beside a FIGO
grade, dysplasia, hepatitis activity) are not the tumour grade. Answer with the group and a
one-sentence reason."""

SCHEMA = {
    "type": "object",
    "properties": {
        "group": {"type": "string", "enum": ["registry", "model", "artefact"]},
        "reason": {"type": "string"},
    },
    "required": ["group", "reason"],
    "additionalProperties": False,
}
FIELD = {"t": "pathologic T category", "grade": "histologic grade", "histology": "histologic type"}


def run(model: str):
    s = pd.read_csv(A / "validation2_sample.csv")
    rep = pd.read_csv(ROOT / "data" / "raw" / "TCGA_Reports.csv")
    rep["barcode"] = rep.patient_filename.str.split(".").str[0]
    text = dict(zip(rep.barcode, rep.text))
    done = set()
    if OUT.exists():
        done = {json.loads(l)["n"] for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = s[~s.n.isin(done)]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    for i, r in enumerate(todo.itertuples(), 1):
        user = (f"Field: {FIELD[r.field]}\nRegistry value: {r.gold}\n"
                f"Model's value: {r.predicted}\nModel's quote: {r.evidence}\n\n"
                f"Report:\n{text[r.barcode]}")
        t0 = time.time()
        proc = subprocess.run(
            [CLAUDE, "-p", "--tools", "", "--no-session-persistence", "--model", model,
             "--output-format", "json", "--system-prompt", SYSTEM, "--json-schema", json.dumps(SCHEMA)],
            input=user, capture_output=True, text=True, encoding="utf-8", timeout=300)
        try:
            res = json.loads(proc.stdout)
        except json.JSONDecodeError:
            res = {"is_error": True, "result": (proc.stdout or proc.stderr)[:500]}
        blob = (str(res.get("result", "")) + proc.stderr).lower()
        if res.get("is_error") or "api error" in blob:
            if any(w in blob for w in LIMIT_WORDS):
                print(f"usage limit after {i - 1}; re-run to resume", flush=True)
                sys.exit(2)
            print(f"API error after {i - 1}, nothing written:\n{str(res.get('result'))[:400]}", flush=True)
            sys.exit(3)
        obj = res.get("structured_output") or {}
        if obj.get("group") not in ("registry", "model", "artefact"):
            print(f"unparseable output for n={r.n}; stopping", flush=True)
            sys.exit(4)
        used = [m for m in (res.get("modelUsage") or {}) if "haiku" not in m] or list(res.get("modelUsage") or {})
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"n": int(r.n), "group": obj["group"], "reason": obj.get("reason", ""),
                                "model_id": used[0] if used else None,
                                "latency_s": round(time.time() - t0, 1)}) + "\n")
        if i % 10 == 0:
            print(f"  {i}/{len(todo)}", flush=True)


REL_SYSTEM = """You are checking labels in a released dataset built on pathology reports.
For one report you are given a field and the value a cancer registry recorded for it. Read the
whole report and say what it states about that field, relative to the registry value.

For T category or histologic grade, answer one of:
stated - the report states the registry's value and no competing value for the tumour;
ambiguous - the report states the registry's value and also at least one different value
  (for example two tumours with different T categories, or a grade range such as "II-III");
contradicted - the report states a value for the field, but never the registry's;
absent - the report states no value for the field.
A report value counts as the registry's if it is the same category in another form ("pT2a" for T2a,
"moderately differentiated" for G2, "3/3" for G3, "high grade" for G3). A coarser report value
(pT1 when the registry says T1a) does not state the registry's value. Specimen block labels
("T1-3", "G1 - lymph nodes"), option lists in forms, Gleason scores, nuclear grade beside a
FIGO/WHO grade, dysplasia and hepatitis grades are not values for the field.

For histologic type, answer named if the report names the registry's diagnosis, in the same or
equivalent words (for example urothelial carcinoma for transitional cell carcinoma), else not_named.
Answer with the status and a one-sentence reason."""

REL_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["stated", "ambiguous", "contradicted", "absent", "named", "not_named"]},
        "reason": {"type": "string"},
    },
    "required": ["status", "reason"],
    "additionalProperties": False,
}
REL_OUT = A / "second_reviewer_release2.jsonl"


def run_release(model: str):
    s = pd.read_csv(A / "release_val2_sample.csv")
    rep = pd.read_csv(ROOT / "data" / "raw" / "TCGA_Reports.csv")
    rep["barcode"] = rep.patient_filename.str.split(".").str[0]
    text = dict(zip(rep.barcode, rep.text))
    done = set()
    if REL_OUT.exists():
        done = {json.loads(l)["n"] for l in REL_OUT.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = s[~s.n.isin(done)]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    for i, r in enumerate(todo.itertuples(), 1):
        user = f"Field: {FIELD[r.field]}\nRegistry value: {r.registry_value}\n\nReport:\n{text[r.barcode]}"
        proc = subprocess.run(
            [CLAUDE, "-p", "--tools", "", "--no-session-persistence", "--model", model,
             "--output-format", "json", "--system-prompt", REL_SYSTEM, "--json-schema", json.dumps(REL_SCHEMA)],
            input=user, capture_output=True, text=True, encoding="utf-8", timeout=300)
        try:
            res = json.loads(proc.stdout)
        except json.JSONDecodeError:
            res = {"is_error": True, "result": (proc.stdout or proc.stderr)[:500]}
        blob = (str(res.get("result", "")) + proc.stderr).lower()
        if res.get("is_error") or "api error" in blob:
            print(f"API error/limit after {i - 1}; nothing written:\n{str(res.get('result'))[:300]}", flush=True)
            sys.exit(2)
        obj = res.get("structured_output") or {}
        if obj.get("status") not in REL_SCHEMA["properties"]["status"]["enum"]:
            print(f"unparseable output for n={r.n}; stopping", flush=True)
            sys.exit(4)
        with REL_OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"n": int(r.n), "status": obj["status"], "reason": obj.get("reason", "")}) + "\n")
        if i % 10 == 0:
            print(f"  {i}/{len(todo)}", flush=True)


def score_release():
    sup = {"stated", "ambiguous", "named"}
    sec = pd.DataFrame([json.loads(l) for l in REL_OUT.read_text(encoding="utf-8").splitlines() if l.strip()])
    d = pd.read_csv(A / "release_val2_scored.csv").merge(sec, on="n")
    d["first"] = d.reviewer_status
    gt = d[d.field != "histology"]
    out = {"n": int(len(d)),
           "kappa_exact_reviewers": round(float(kappa(d["first"], d.status_y)), 3),
           "agreement_exact_reviewers": round(float((d["first"] == d.status_y).mean()), 3),
           "agreement_binary_reviewers": round(float((d["first"].isin(sup) == d.status_y.isin(sup)).mean()), 3),
           "kappa_binary_reviewers": round(float(kappa(d["first"].isin(sup), d.status_y.isin(sup))), 3),
           "gradeT_binary_second_vs_release": round(float((gt.status_y.isin(sup) == gt.status_x.isin({"stated", "ambiguous"})).mean()), 3),
           "gradeT_binary_first_vs_release": round(float((gt["first"].isin(sup) == gt.status_x.isin({"stated", "ambiguous"})).mean()), 3)}
    (A / "second_reviewer_release2_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    print(pd.crosstab(d["first"], d.status_y))


def kappa(a, b):
    a, b = pd.Series(a).reset_index(drop=True), pd.Series(b).reset_index(drop=True)
    cats = sorted(set(a) | set(b))
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score():
    REG = {"registry_contradicts_text", "abstained_label_absent", "ambiguous_multiple"}
    second = pd.DataFrame([json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()])
    first = pd.read_csv(A / "validation2_verdicts.csv")
    key = pd.read_csv(A / "validation2_key.csv")
    d = first.merge(second, on="n").merge(key, on="n")
    d["audit"] = d.mechanical_class.map(lambda c: "registry" if c in REG else ("artefact" if c == "not_error" else "model"))
    out = {"n": int(len(d)),
           "agreement_reviewers": round(float((d.group_reviewer == d.group).mean()), 3),
           "kappa_reviewers": round(float(kappa(d.group_reviewer, d.group)), 3),
           "agreement_first_vs_audit": round(float((d.group_reviewer == d.audit).mean()), 3),
           "agreement_second_vs_audit": round(float((d.group == d.audit).mean()), 3),
           "kappa_second_vs_audit": round(float(kappa(d.group, d.audit)), 3),
           "second_registry_share_unweighted": round(float((d.group == "registry").mean()), 3),
           "crosstab": pd.crosstab(d.group_reviewer, d.group).to_dict()}
    (A / "second_reviewer_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    print(pd.crosstab(d.group_reviewer, d.group, margins=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--release", action="store_true", help="review the held-out release rows instead")
    a = ap.parse_args()
    if a.release:
        score_release() if a.score else run_release(a.model)
    else:
        score() if a.score else run(a.model)
