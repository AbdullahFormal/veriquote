# TCGA-Reports Label Audit

For every TCGA pathology report in TCGA-Reports that carries a GDC registry value
for **T category**, **grade** or **histologic type**, this dataset records whether
the report text actually supports that registry value.

It contains **no report text**. Rows carry TCGA barcodes and character offsets into
the public TCGA-Reports text, so every row can be checked against the source.

Companion to: *VeriQuote: Registry Labels and Evidence-Grounded Oncology
Extraction* (Abdullah and Hussain, 2026).

## Why it exists

TCGA-Reports (Kefeli & Tatonetti, *Patterns* 2024) is widely used to benchmark
extraction from pathology reports, scored against registry fields from the NCI
Genomic Data Commons (GDC). Those fields were recorded separately from the report
text, and they often disagree with it. In our study cohort, the registry's T
category is not written anywhere in the report for about a third of cases. Raw
accuracy against the registry therefore understates what a model can read from
the report, and by an amount that differs by field and by cancer type.

This file lets any study report **label-supported accuracy**: accuracy restricted
to rows whose registry value the report actually states.

## Files

| File | Contents |
|---|---|
| `label_audit.csv` | 18,106 rows, one per report × field |
| `validation_100.csv` | First 100 stratified error cases with a reviewer's class and reason (this sample guided the extractor fixes) |
| `validation_100_blind.csv` | 100 fresh stratified cases reviewed blind, with the audit's class hidden |
| `validation_release_100.csv` | 100 release rows reviewed blind (round 1; guided the second set of extractor fixes) |
| `validation_release2_100.csv` | 100 fresh release rows reviewed blind after those fixes (round 2; held out) |
| `summary.json` | Status shares per field, for the study cohort and for the remaining reports |

## Columns of `label_audit.csv`

| Column | Meaning |
|---|---|
| `barcode` | TCGA patient barcode (joins to TCGA-Reports `patient_filename` prefix) |
| `project` | TCGA project code, e.g. `KIRC` |
| `field` | `t`, `grade` or `histology` |
| `registry_value` | GDC value used as the label (T category, grade, or ICD-O-3 term) |
| `registry_icdo` | ICD-O-3 morphology code, histology rows only |
| `status` | See below |
| `stated_values` | Distinct values of the field the report asserts, `;`-separated (T and grade) |
| `evidence_spans` | `value@start-end` character offsets into the TCGA-Reports text |
| `single_diagnosis` | 1 if the GDC case has exactly one diagnosis record |
| `in_study_cohort` | 1 if the report is in the paper's cohort for this field |
| `report_chars` | Length of the report text |

### `status`

T category and grade:

- **stated**: the report states the registry value and no competing value.
- **ambiguous**: the report states the registry value and at least one other value.
- **contradicted**: the report states a value for the field, but never the registry's.
- **absent**: the report states no value for the field.

Histology:

- **term_present**: the content words of the registry's ICD-O-3 term occur in the report.
- **term_absent**: they do not. This is usually a vocabulary difference (for example
  *papillary renal cell carcinoma* in the report against *Papillary adenocarcinoma,
  NOS* in the registry), not a different diagnosis. See the paper's ICD-O-3 analysis.

## Study-cohort summary

| Field | n | stated | ambiguous | contradicted | absent |
|---|---|---|---|---|---|
| T category | 4,635 | 61.3% | 2.7% | 4.4% | 31.5% |
| Grade | 2,532 | 74.3% | 15.8% | 3.6% | 6.3% |
| Histology | 6,195 | term present 78.1%, term absent 21.9% | | | |

## How it was made

Deterministic string rules, with no model involved (`src/tbv/audit.py`,
`scripts/build_label_audit.py` in the code release):

- TNM categories, with c/p/y/r/a prefixes, OCR digit confusions (`pTla` → T1a),
  substages (`T1b1`), synoptic fields (`T Stage: 2`), and guards against
  topography codes (`T-24100`), plain words (`TO`, `TONGUE`), form text listing
  options (`(pT1 and pT2 tumors)`) and section designations.
- Grade in numeric and descriptive vocabularies, including ranges ("grade 2-3",
  "moderately to poorly differentiated") and OCR roman numerals ("Grade 11").
  Other grading scales (Gleason, hepatitis, dysplasia, CIN/PIN/DCIS), specimen
  labels and section keys ("cassette G1", "G1 - five lymph nodes") are excluded.
  Frozen-section grades give way to final ones, and a nuclear grade gives way to
  a FIGO/histologic/WHO grade (except Fuhrman).
- Two-tier "high/low grade" supports G3-G4 and G1-G2 respectively, for the purpose
  of deciding support only.

**Validation.**
- **Recall.** Where a model extracted the value correctly and quoted locatable
  evidence, the value is in the report by construction. The extractor finds it in
  99.1% (grade, n=1,224), 99.6% (histology, n=1,449) and 100% (T, n=1,119) of
  these cases.
- **Class boundaries.** Two stratified samples of 100 error cases were reviewed by
  an AI reviewer (Claude), reading the full report, not by a clinician.
  - **First sample.** This one guided the extractor fixes, and after them agrees
    with the audit 88% of the time on whether the registry or the model was out
    of step.
  - **Second sample.** This one was fresh and blind, with the audit's classes
    hidden. Agreement is 79%. The reviewer-weighted registry share is 41.4% (95%
    CI 35.5–47.7%), against the audit's 40.0% at the time. The second set of
    fixes (below) lowers the audit's share to 37.5%, inside that interval.

## How reliable are the row labels?

The release rows were checked in two blind rounds of 100 rows (10 per status per
field), each from reports used in no earlier sample. Round 1 exposed extractor
faults (section keys and block labels read as competing values, precursor-lesion
and frozen-section grades, nuclear grade treated as competing with FIGO grade,
missed synoptic and OCR forms). They were fixed; round 2 was drawn afterwards and
is the held-out test. T and grade rows (80 per round):

| Question | Round 1, original extractor | Round 2, current release (held out) |
|---|---|---|
| Exact status (stated / ambiguous / contradicted / absent) | 57.5% | **72.5%** |
| Report supports the registry value? (stated or ambiguous vs. the rest) | 78.8% | **91.2%** |
| ...when the release says *supported* | 90.0% correct | **97.5%** correct |
| ...when the release says *not supported* | 67.5% correct | **85.0%** correct |

Part of the gain is the easier round-2 sample: the original extractor scores
70.0% / 90.0% on the round-2 rows, so the fixes themselves add about 2.5 / 1
points on fresh data. Weighted to the cohort's status mix, the binary flag is
right for about 99% of T rows and 97% of grade rows.

**Reproducibility of the review.** A second, independent AI reviewer (same model
family) re-judged the round-2 rows blind: 93% agreement on exact status
(κ = 0.91), 98% on supported / not supported (κ = 0.96). Both reviewers agree with
the release's binary flag on 91.2% of T and grade rows. Verdicts:
`validation_release2_second_reviewer.csv`.

**Recommendation:** use the release as a binary flag,
`supported = status in {stated, ambiguous}`. Do not rely on *ambiguous* by
itself: a reader judged 13 of 20 such rows plainly stated in round 2 (block or
nodule labels, a hepatitis grade, a separate architectural grade). Aggregate
shares hold up after reweighting: T supported 64.2% (95% CI 52–70%) against the
release's 64.0%; grade supported 92.7% (76–94%) against 90.1%. Grade
"ambiguous" is overstated (about 6% true against 15.8% labeled). For histology,
`term_absent` means different wording, not a missing diagnosis, in 9 of 10 rows
in each round; use ICD-O-3 codes instead. Verdicts are in
`validation_release_100.csv` and `validation_release2_100.csv`.

## Known limitations

- **Histology status is a word-presence test**, not an extraction: the words may
  appear in a differential diagnosis or a negation.
- **"Stated" means written in the report.** Registry values derived by a registrar
  from extent descriptions (common for T) appear as `absent` even when they are
  clinically correct.
- **No clinician review.** The class boundaries were reviewed by an AI, not a
  clinician; clinical review of `validation_100.csv` would strengthen them.
- **Version dependence.** GDC values can change between data releases. These
  labels were retrieved for the paper (September 2026); compare `registry_value`
  before joining to other releases.

## License and attribution

- **Report text** belongs to TCGA-Reports (Kefeli & Tatonetti, *Patterns* 5(3):100933,
  2024; Mendeley Data doi:10.17632/hyg5xkznpx.1; CC BY 4.0). This dataset does not
  redistribute it.
- **Registry values** are open-access clinical data from the NCI Genomic Data
  Commons (GDC), retrieved from the public GDC API without authentication. The GDC
  states that open-access data "can be used in publications or presentations with
  proper accreditation". Users of open data must follow the NIH Genomic Data
  Sharing Policy, must not attempt to identify research participants, and should
  acknowledge the datasets and the repository. Its pages contain no clause
  prohibiting redistribution of open-access values. Please acknowledge the TCGA
  program and the GDC, and cite: Heath, A.P., Ferretti, V., Agrawal, S. et al.
  *The NCI Genomic Data Commons.* Nat Genet 53, 257–262 (2021),
  doi:10.1038/s41588-021-00791-5.
- **Use condition:** do not use this file, alone or combined with other data, in
  any attempt to identify the individuals from whom the TCGA data were obtained.
- **This audit** is released under CC BY 4.0 (Zenodo,
  doi:10.5281/zenodo.25042073). Please cite it, the paper, and TCGA-Reports.
