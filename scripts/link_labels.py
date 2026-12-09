"""Link TCGA-Reports rows to their GDC clinical stage/grade labels.

The report text and the labels come from independent sources: the text is the
pathologist's narrative, the labels are curated clinical fields in the Genomic
Data Commons. That independence is what makes the checker evaluation objective
-- we know which extractions are wrong without anyone grading them.

Writes data/processed/tcga_labels.csv and prints per-field coverage.
"""

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "data" / "raw" / "TCGA_Reports.csv"
OUT = ROOT / "data" / "processed" / "tcga_labels.csv"

ENDPOINT = "https://api.gdc.cancer.gov/cases"
FIELDS = ",".join([
    "submitter_id",
    "project.project_id",
    "diagnoses.ajcc_pathologic_stage",
    "diagnoses.ajcc_pathologic_t",
    "diagnoses.ajcc_pathologic_n",
    "diagnoses.ajcc_pathologic_m",
    "diagnoses.primary_diagnosis",
    "diagnoses.tumor_grade",
    "diagnoses.morphology",
])
BATCH = 400


def fetch(barcodes: list[str], retries: int = 3) -> list[dict]:
    body = {
        "filters": {"op": "in", "content": {"field": "submitter_id", "value": barcodes}},
        "fields": FIELDS,
        "format": "JSON",
        "size": len(barcodes) * 2,
    }
    req = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["data"]["hits"]
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return []


def flatten(hit: dict) -> dict:
    diags = hit.get("diagnoses") or [{}]
    d = diags[0]
    return {
        "barcode": hit.get("submitter_id"),
        "project_id": (hit.get("project") or {}).get("project_id"),
        "stage": d.get("ajcc_pathologic_stage"),
        "t": d.get("ajcc_pathologic_t"),
        "n": d.get("ajcc_pathologic_n"),
        "m": d.get("ajcc_pathologic_m"),
        "primary_diagnosis": d.get("primary_diagnosis"),
        "grade": d.get("tumor_grade"),
        "morphology": d.get("morphology"),
        # >1 means the case has several diagnoses; these are the "multiple
        # tumours" cases RQ5 treats as their own error category.
        "n_diagnoses": len(diags),
    }


def main() -> None:
    reports = pd.read_csv(REPORTS)
    barcodes = reports.patient_filename.str.split(".").str[0].unique().tolist()
    print(f"{len(barcodes)} unique barcodes")

    rows = []
    for i in range(0, len(barcodes), BATCH):
        chunk = barcodes[i:i + BATCH]
        rows.extend(flatten(h) for h in fetch(chunk))
        print(f"\r  {min(i + BATCH, len(barcodes))}/{len(barcodes)}", end="", flush=True)
    print()

    labels = pd.DataFrame(rows).drop_duplicates(subset="barcode")
    merged = (
        reports.assign(barcode=reports.patient_filename.str.split(".").str[0])
        .merge(labels, on="barcode", how="left")
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    merged.drop(columns=["text"]).to_csv(OUT, index=False)

    n = len(merged)
    print(f"\nwrote {OUT}  ({n} rows)\n")
    print("coverage (non-null / total):")
    for col in ["project_id", "stage", "t", "n", "m", "primary_diagnosis", "grade", "morphology"]:
        c = merged[col].notna().sum()
        print(f"  {col:20s} {c:5d}  {c / n:6.1%}")

    multi = (merged.n_diagnoses > 1).sum()
    print(f"\n  cases with >1 diagnosis {multi} ({multi / n:.1%})")
    print(f"  distinct cancer projects {merged.project_id.nunique()}")
    print("\ntop stage values:")
    print(merged.stage.value_counts().head(12).to_string())


if __name__ == "__main__":
    main()
