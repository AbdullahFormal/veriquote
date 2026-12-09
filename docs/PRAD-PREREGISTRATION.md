# Second dataset: prostatectomy reports (pre-registration)

Written 2026-12-01, **before any language model was run on this dataset**.

## Data
- Source: Zenodo 10.5281/zenodo.13685448 (record 14175293), CC BY 4.0, from
  "Comprehensive testing of large language models for extraction of structured
  data in pathology" (Communications Medicine, 2025).
- 579 report parts from 340 radical-prostatectomy patients, one German
  institution, 2020-2022. English versions machine-translated (DeepL).
- Labels per patient, taken from the report text by a trained annotator under
  a pathologist's supervision.
- Stays local (`data/raw/prad_zenodo/`, gitignored); not redistributed.

## Units and labels (`tbv.data.load_prad`)
- One record per patient: report parts joined in Sub_ID order.
- T: `pT` without the prefix. 7 patients labelled `-` are dropped (333 left).
- Grade: `WHO_GG` as "Grade Group N", field `grade_group`. 5 labelled `-` are
  dropped. 8 labelled "Not mentioned" are kept with gold "not stated", whose
  correct answer is an abstention (335 left).
- Histology is not evaluated: the subtype label is 85% "acinar" and is a
  subtype, not a WHO/ICD-O type comparable with the TCGA field.

## Fixed in advance
- Prompts: identical to TCGA for T. Grade asks for the ISUP (WHO) grade group
  (`schema.FIELDS["grade_group"]`), because that is the grade scale of the
  labels.
- Scoring: `scoring.grade_group_match`; Gleason answers are not converted.
- Extractor `E_f` for grade group (`audit.stated_grade_group`), written from the
  ISUP 2014 convention: explicit "grade group N"/"GG N"/"ISUP N"; a reference
  table row marked "X"; a Gleason sum on a line containing "Gleason", mapped
  by the ISUP rule; German "7a"/"7b". Its recall against the human labels
  was checked before any model run: 99.7% of grade groups and 100% of T
  categories are found in the report text.
- Models, decoding, conditions (direct, cite, retrieve-cite), checkers and
  the value-in-quote score are unchanged from TCGA.
- Algorithm 1 thresholds are transferred unchanged from the TCGA validation
  cells; recall at exactly 10% FPR is also reported.
- Errors are defined against the human labels.

## Deviations (recorded after the model runs)

1. **Grade-group tick mark, case (2026-12-01, after the cite checker runs).**
   The pre-registered `_GG_TABLE_ROW` pattern matched the tick in the reference
   table only as an upper-case `X`. 333 of the 340 reports use a lower-case `x`.
   The pre-model recall check (99.7%) did not reveal this, because the reports
   also state the Gleason score on a line of its own. The models, however,
   quote the table for 16% (qwen3) and 42% (llama3.1) of grade-group answers,
   so as pre-registered Algorithm 1 flagged 16% and 30% of correct answers.
   The pattern now accepts `x` or `X`; nothing else changed. The pre-registered
   pattern is kept as `audit._GG_TABLE_ROW_PREREG`, and `prad_analysis.py`
   reports both (`rq2_prereg_extractor`, `rq3_label_stated.*.stated_prereg_extractor`).
   The paper reports both (Table `tab:prad2`).
2. **Additions not in the protocol:** the hybrid BM25 + MedCPT retrieve-cite
   runs, and checkers on the retrieve-cite runs as a larger error set for RQ2.
