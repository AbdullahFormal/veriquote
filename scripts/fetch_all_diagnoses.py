"""Fetch every GDC diagnosis record for the multi-diagnosis cases.

`link_labels.py` keeps only diagnoses[0], which is why multi-diagnosis cases are
excluded from the headline results: the first record need not be the tumour the
report describes. This script keeps all of them, one row per diagnosis, so the
exclusion can be analysed instead of only asserted.

Writes data/processed/tcga_multi_diagnoses.csv.
"""

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "processed" / "tcga_labels.csv"
OUT = ROOT / "data" / "processed" / "tcga_multi_diagnoses.csv"

ENDPOINT = "https://api.gdc.cancer.gov/cases"
DIAG = [
    "diagnosis_id", "submitter_id", "classification_of_tumor",
    "diagnosis_is_primary_disease", "ajcc_pathologic_stage", "ajcc_pathologic_t",
    "ajcc_pathologic_n", "ajcc_pathologic_m", "primary_diagnosis", "tumor_grade",
    "morphology", "tissue_or_organ_of_origin", "site_of_resection_or_biopsy",
    "days_to_diagnosis", "prior_malignancy", "synchronous_malignancy",
]
FIELDS = ",".join(["submitter_id", "project.project_id"] + [f"diagnoses.{f}" for f in DIAG])
BATCH = 200


def fetch(barcodes: list[str], retries: int = 4) -> list[dict]:
    body = {
        "filters": {"op": "in", "content": {"field": "submitter_id", "value": barcodes}},
        "fields": FIELDS, "format": "JSON", "size": len(barcodes) * 2,
    }
    req = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)["data"]["hits"]
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))
    return []


def main() -> None:
    labels = pd.read_csv(LABELS)
    multi = labels[labels.n_diagnoses > 1].barcode.unique().tolist()
    print(f"{len(multi)} multi-diagnosis cases")
    rows = []
    for i in range(0, len(multi), BATCH):
        for hit in fetch(multi[i:i + BATCH]):
            for k, d in enumerate(hit.get("diagnoses") or []):
                rows.append({"barcode": hit.get("submitter_id"),
                             "project_id": (hit.get("project") or {}).get("project_id"),
                             "diag_index": k, **{f: d.get(f) for f in DIAG}})
        print(f"\r  {min(i + BATCH, len(multi))}/{len(multi)}", end="", flush=True)
    print()
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(df)} diagnosis rows, {df.barcode.nunique()} cases)")


if __name__ == "__main__":
    main()
