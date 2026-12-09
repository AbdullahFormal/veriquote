"""Build the TCGA-Reports label-audit release.

    python scripts/build_label_audit.py

For every TCGA-Reports report that carries a GDC value for a field, records
whether the report text supports that registry value. No report text is
written: rows carry barcodes and character offsets into the public
TCGA-Reports text (Kefeli & Tatonetti, Patterns 2024; CC BY 4.0).

Fields: T category and grade (deterministic stated-value extractor, recall
0.995-1.000 on correct model extractions), histology (registry ICD-O-3 term;
content-word presence only, since diagnoses are free prose).

Status for T and grade:
  stated        the report states the registry value and no competing value
  ambiguous     the report states the registry value and at least one other
  contradicted  the report states a value, but never the registry's
  absent        the report states no value for the field
Status for histology:
  term_present  the registry term's content words occur in the report
  term_absent   they do not (usually a vocabulary difference, see the paper)

Output: release/label_audit/{label_audit.csv, validation_100.csv, summary.json}
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tbv import audit, data  # noqa: E402

OUT = ROOT / "release" / "label_audit"


def status_tnm_grade(text: str, gold: str, field: str) -> tuple[str, list]:
    hits = audit.tnm_hits(text, "t") if field == "t" else audit.grade_hits(text)
    values = []
    for v, _, _ in hits:
        if v not in values:
            values.append(v)
    supported = audit.value_supported(text, gold, field)
    if supported:
        st = "ambiguous" if audit.distinct_assertions(values, field) > 1 else "stated"
    else:
        st = "contradicted" if values else "absent"
    return st, hits


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = data.load(single_diagnosis_only=False)
    cohorts = {f: set(data.cohort(data.load(), f).barcode) for f in ("t", "grade", "histology")}
    label_col = {"t": "t", "grade": "grade", "histology": "primary_diagnosis"}

    rows = []
    for r in df.itertuples(index=False):
        for field, col in label_col.items():
            gold = getattr(r, col)
            if not isinstance(gold, str) or not gold.strip() or gold in ("Not Reported", "Unknown"):
                continue
            base = {"barcode": r.barcode, "project": r.project_id.replace("TCGA-", ""),
                    "field": field, "registry_value": gold,
                    "single_diagnosis": int(r.n_diagnoses == 1),
                    "in_study_cohort": int(r.barcode in cohorts[field]),
                    "report_chars": len(r.text)}
            if field == "histology":
                base.update(status="term_present" if audit.histology_terms_present(r.text, gold) else "term_absent",
                            registry_icdo=r.morphology if isinstance(r.morphology, str) else "",
                            stated_values="", evidence_spans="")
            else:
                st, hits = status_tnm_grade(r.text, gold, field)
                vals = []
                for v, _, _ in hits:
                    if v not in vals:
                        vals.append(v)
                base.update(status=st, registry_icdo="", stated_values=";".join(vals),
                            evidence_spans=";".join(f"{v}@{a}-{b}" for v, a, b in hits))
            rows.append(base)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "label_audit.csv", index=False)

    # validation verdicts (no report text in them)
    v = pd.read_csv(ROOT / "runs" / "_audit" / "validation_verdicts.csv")
    a = pd.read_csv(ROOT / "runs" / "_audit" / "audit_validation.csv")
    keep = ["n", "barcode", "field", "registry_says", "model_said", "machine_class"]
    v.merge(a[keep], on="n").to_csv(OUT / "validation_100.csv", index=False)
    # second, blind sample: reviewed with the audit's classes hidden
    v2 = pd.read_csv(ROOT / "runs" / "_audit" / "validation2_scored.csv").merge(
        pd.read_csv(ROOT / "runs" / "_audit" / "validation2_sample.csv"), on="n")
    v2[["n", "barcode", "field", "model", "condition", "gold", "predicted", "mechanical_class",
        "reviewer_class", "group_reviewer", "note"]].to_csv(OUT / "validation_100_blind.csv", index=False)
    # third sample: the release rows themselves, reviewed blind
    v3 = pd.read_csv(ROOT / "runs" / "_audit" / "release_val_scored.csv").merge(
        pd.read_csv(ROOT / "runs" / "_audit" / "release_val_sample.csv")[["n", "barcode", "registry_value"]], on="n")
    v3[["n", "barcode", "field", "registry_value", "status", "reviewer_status", "note"]].to_csv(
        OUT / "validation_release_100.csv", index=False)
    # fourth sample: fresh release rows after the fixes round 3 prompted (held out)
    v4 = pd.read_csv(ROOT / "runs" / "_audit" / "release_val2_scored.csv").merge(
        pd.read_csv(ROOT / "runs" / "_audit" / "release_val2_sample.csv")[["n", "barcode", "registry_value"]], on="n")
    v4[["n", "barcode", "field", "registry_value", "status", "reviewer_status", "note"]].to_csv(
        OUT / "validation_release2_100.csv", index=False)

    summ = {}
    for (field, cohort), g in out.groupby(["field", "in_study_cohort"]):
        summ[f"{field}|cohort={cohort}"] = {"n": int(len(g)),
                                             **{k: round(float(x), 4) for k, x in g.status.value_counts(normalize=True).items()}}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    print(len(out), "rows ->", OUT)


if __name__ == "__main__":
    main()
