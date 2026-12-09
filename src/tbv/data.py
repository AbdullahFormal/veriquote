"""Dataset loading and cohort definitions.

Datasets are swapped by writing a new loader that returns the same frame shape:
one row per report, with `text` plus whatever label columns exist. Everything
downstream keys off `TASKS`, not off TCGA specifically.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


@dataclass(frozen=True)
class Task:
    name: str
    label_col: str
    coarse_col: str | None
    # A project is in the cohort only if this share of its cases carry the
    # label. Below the threshold the label is absent by clinical convention
    # (gliomas are not AJCC staged, ovarian uses FIGO), not by accident.
    min_project_coverage: float
    primary: bool = True


# Primary tasks are the ones whose label is actually stated in the report text
# (F10): T ~52% verbatim, grade ~51%, histology ~9% but present under different
# vocabulary. Stage is secondary because its label appears verbatim in 4.3% of
# reports -- it is derived by a registrar from T/N/M, not written by the
# pathologist, so there is usually no span to quote. See D9.
PRIMARY = ("t", "grade", "histology")
SECONDARY = ("stage", "n", "m")

TASKS = {
    "t": Task("t", "t", "t_coarse", 0.40, primary=True),
    "grade": Task("grade", "grade", None, 0.40, primary=True),
    "histology": Task("histology", "primary_diagnosis", None, 0.90, primary=True),
    "stage": Task("stage", "stage", "stage_coarse", 0.40, primary=False),
    "n": Task("n", "n", "n_coarse", 0.40, primary=False),
    "m": Task("m", "m", "m_coarse", 0.40, primary=False),
}

_STAGE_RE = re.compile(r"stage\s+(0|I{1,3}V?|IV)", re.IGNORECASE)
_TNM_RE = re.compile(r"^(T|N|M)(X|\d)", re.IGNORECASE)


def coarse_stage(value: object) -> str | None:
    """'Stage IIIA' -> 'III'. Substage letters are dropped so exact-match and
    coarse-match accuracy can both be reported."""
    if not isinstance(value, str):
        return None
    m = _STAGE_RE.match(value.strip())
    return m.group(1).upper() if m else None


def coarse_tnm(value: object) -> str | None:
    """'T2b' -> 'T2'. 'TX' stays 'TX' (genuinely unknown, not a substage)."""
    if not isinstance(value, str):
        return None
    m = _TNM_RE.match(value.strip())
    return (m.group(1) + m.group(2)).upper() if m else None


def load(single_diagnosis_only: bool = True) -> pd.DataFrame:
    """Reports joined to their GDC labels.

    `single_diagnosis_only` drops cases carrying several diagnoses, where the
    label is ambiguous: there is no principled way to say which diagnosis the
    report's stage refers to. Those cases are ~35% of the corpus and are
    analysed separately as an RQ5 error category.
    """
    reports = pd.read_csv(RAW / "TCGA_Reports.csv")
    labels = pd.read_csv(PROCESSED / "tcga_labels.csv")

    reports["barcode"] = reports.patient_filename.str.split(".").str[0]
    df = reports.merge(labels.drop(columns=["patient_filename"]), on="barcode", how="left")

    # TCGA barcode is TCGA-<TSS>-<participant>; TSS identifies the contributing
    # institution, which is the grouping variable for held-out-hospital splits.
    df["tss"] = df.barcode.str.split("-").str[1]

    df["stage_coarse"] = df.stage.map(coarse_stage)
    for c in ("t", "n", "m"):
        df[f"{c}_coarse"] = df[c].map(coarse_tnm)

    df["n_chars"] = df.text.str.len()

    if single_diagnosis_only:
        df = df[df.n_diagnoses == 1].copy()

    return df.reset_index(drop=True)


_NOT_REPORTED = {"Not Reported", "not reported", "Unknown", "unknown",
                 "Not Allowed To Collect", "--"}


def load_multi() -> pd.DataFrame:
    """The multi-diagnosis cases excluded from the headline results, labelled
    from the one GDC diagnosis record flagged `diagnosis_is_primary_disease`.

    `link_labels.py` keeps diagnoses[0], which is the primary-disease record in
    only 44% of these cases; the rest are recurrences, metastases or prior
    cancers. Every multi-diagnosis case has exactly one primary-disease record
    (scripts/fetch_all_diagnoses.py), so this rule is unambiguous.
    """
    reports = pd.read_csv(RAW / "TCGA_Reports.csv")
    reports["barcode"] = reports.patient_filename.str.split(".").str[0]
    diags = pd.read_csv(PROCESSED / "tcga_multi_diagnoses.csv")
    prim = diags[diags.diagnosis_is_primary_disease == True].drop_duplicates("barcode")  # noqa: E712
    first = diags[diags.diag_index == 0].drop_duplicates("barcode").set_index("barcode")

    def clean(s):
        return s.where(~s.isin(_NOT_REPORTED))

    lab = pd.DataFrame({
        "barcode": prim.barcode.values,
        "project_id": prim.project_id.values,
        "t": clean(prim.ajcc_pathologic_t).values,
        "grade": clean(prim.tumor_grade).values,
        "primary_diagnosis": clean(prim.primary_diagnosis).values,
        "classification_of_tumor": prim.classification_of_tumor.values,
        "primary_is_first": (prim.diag_index == 0).values,
    })
    for c, src in (("t", "ajcc_pathologic_t"), ("grade", "tumor_grade"),
                   ("primary_diagnosis", "primary_diagnosis")):
        lab[f"{c}_first"] = clean(first[src]).reindex(lab.barcode).values
    n_diag = diags.groupby("barcode").size()
    lab["n_diagnoses"] = lab.barcode.map(n_diag)
    df = reports.merge(lab, on="barcode", how="inner")
    df["tss"] = df.barcode.str.split("-").str[1]
    df["t_coarse"] = df.t.map(coarse_tnm)
    df["n_chars"] = df.text.str.len()
    return df.reset_index(drop=True)


def cohort_multi(df_multi: pd.DataFrame, task: str) -> pd.DataFrame:
    """Same project rule as the headline cohort: only projects where the label
    is conventional in the single-diagnosis data."""
    keep = set(cohort(load(), task).project_id.unique())
    col = TASKS[task].label_col
    return df_multi[df_multi.project_id.isin(keep) & df_multi[col].notna()].reset_index(drop=True)


PRAD = RAW / "prad_zenodo"


def load_prad() -> pd.DataFrame:
    """Prostatectomy reports with labels extracted from the report text by a
    trained annotator under a pathologist's supervision (Zenodo
    10.5281/zenodo.13685448, CC BY 4.0). One row per patient: a patient's
    report parts (Sub_ID) are joined in order, because the labels are per
    patient. '-' labels are dropped; 'Not mentioned' becomes "not stated",
    whose correct answer is an abstention."""
    r = pd.read_excel(PRAD / "PRAD_reports_eng.xlsx").sort_values(["ID", "Sub_ID"])
    g = pd.read_excel(PRAD / "PRAD_ground_truth.xlsx")
    text = r.groupby("ID", sort=False).Report.apply(
        lambda s: "\n\n".join(str(x).strip() for x in s))
    df = g.merge(text.rename("text"), left_on="ID", right_index=True, how="inner")
    df["barcode"] = "PRAD-" + df.ID.astype(str)
    df["project_id"] = "PRAD-ZENODO"
    df["tss"] = "PRAD"
    df["n_report_parts"] = df.ID.map(r.groupby("ID").size())

    def t_label(v):
        v = str(v).strip()
        if v in ("-", "nan", ""):
            return None
        if v.lower() == "not mentioned":
            return "not stated"
        return v[1:] if v.lower().startswith("pt") else v

    def gg_label(v):
        v = str(v).strip()
        if v in ("-", "nan", ""):
            return None
        if v.lower() == "not mentioned":
            return "not stated"
        return "Grade Group " + v.upper().replace("GG", "")

    df["t"] = df.pT.map(t_label)
    df["grade_group"] = df.WHO_GG.map(gg_label)
    df["t_coarse"] = df.t.map(coarse_tnm)
    df["n_chars"] = df.text.str.len()
    return df.reset_index(drop=True)


def cohort(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Rows usable for one task: projects where the label is conventional, and
    within those, rows that actually carry it."""
    t = TASKS[task]
    coverage = df.groupby("project_id")[t.label_col].apply(lambda s: s.notna().mean())
    keep = coverage[coverage >= t.min_project_coverage].index
    return df[df.project_id.isin(keep) & df[t.label_col].notna()].reset_index(drop=True)


def summary(df: pd.DataFrame, primary_only: bool = False) -> pd.DataFrame:
    rows = []
    for name, task in TASKS.items():
        if primary_only and not task.primary:
            continue
        c = cohort(df, name)
        rows.append({
            "task": name,
            "role": "primary" if task.primary else "secondary",
            "reports": len(c),
            "projects": c.project_id.nunique(),
            "institutions": c.tss.nunique(),
            "classes": c[task.label_col].nunique(),
            "median_chars": int(c.n_chars.median()) if len(c) else 0,
        })
    return pd.DataFrame(rows)
