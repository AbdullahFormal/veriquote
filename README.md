# VeriQuote

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25042067.svg)](https://doi.org/10.5281/zenodo.25042067)

Code and per-record outputs for **VeriQuote: Registry Labels and
Evidence-Grounded Oncology Extraction** (Muhammad Abdullah and Ijaz Hussain,
manuscript, 2026).

Two local 8B models, `qwen3:8b` and `llama3.1:8b`, extract the T category,
grade, and histologic type from pathology reports, each with a verbatim quote.
Seven checkers score each answer. A deterministic check that the quote states
the answered value then accepts the answer or flags it for a registrar. A
deterministic audit compares each registry label with the report text. The
local runs need one 8 GB GPU. Claude Opus 5.5 serves as a frontier reference on
200 reports per field.

## Contents

| Path | Contents |
|---|---|
| `src/tbv/` | Library: data loading, prompts and output schema, retrieval (BM25, BGE, MedCPT, hybrid), checkers, scoring, the label audit, ensembles |
| `scripts/` | One script per experiment or analysis; each starts with a docstring that says what it does and how to run it |
| `tests/` | Unit tests (`pytest tests`) |
| `runs/` | Every extraction and checker run: one folder per run, with `manifest.json` (configuration, model fingerprint, prompts, schema) and `records.jsonl` (one line per report) |
| `runs/_audit/` | The error audit, the validation samples and every reviewer's verdicts |
| `results/` | The tables and numbers behind the paper |
| `label_audit/` | The TCGA-Reports label audit (18,106 report-field pairs) with its datasheet; also archived on its own on Zenodo (doi:10.5281/zenodo.25042073) |
| `docs/PRAD-PREREGISTRATION.md` | Protocol for the prostatectomy analysis, written before any model ran on those reports |

## Data you need to obtain

None of the source corpora is redistributed here.

1. **TCGA-Reports** (Kefeli and Tatonetti, *Patterns*, 2024; Mendeley Data,
   doi:10.17632/hyg5xkznpx.1; CC BY 4.0):
   `python scripts/fetch_tcga.py` writes `data/raw/TCGA_Reports.csv`.
2. **GDC registry labels** (open-access clinical data of the NCI Genomic Data
   Commons): `python scripts/link_labels.py` writes
   `data/processed/tcga_labels.csv`; `python scripts/fetch_all_diagnoses.py`
   adds the cases with several diagnosis records.
3. **Prostatectomy reports** (Grothey et al., *Communications Medicine*, 2025;
   Zenodo, doi:10.5281/zenodo.14175293; CC BY 4.0): put
   `PRAD_reports_eng.xlsx` and `PRAD_ground_truth.xlsx` in
   `data/raw/prad_zenodo/`, then run `python scripts/restore_prad_quotes.py`
   (see below).
4. **MedNLI** (Romanov and Shivade, 2018) is credentialed PhysioNet data. It is
   needed only to train the clinical NLI checker: unpack release 1.0.0 under
   `data/extracted/mednli/` and run `python scripts/train_mednli.py --epochs 2`,
   which writes `models/deberta-large-mednli/`. The fine-tuned weights are not
   released because they derive from MedNLI. Without them, the code falls back
   to the general NLI model for the clinical column.

## Setup

- Python 3.14 (tested with 3.14.7). Install PyTorch for your CUDA version first
  (see pytorch.org), then `pip install -r requirements.txt`.
- [Ollama](https://ollama.com) with the two extractors, which are also the
  judges: `ollama pull qwen3:8b` and `ollama pull llama3.1:8b` (4-bit,
  Q4_K_M). Runs use temperature 0, seed 0, and an 8,192-token context.
- The paper's runs used one laptop RTX 4060 with 8 GB of memory.
- `pytest tests` should pass: 154 tests, of which 8 need the TCGA data and are
  skipped without it.
- The frontier reference (`scripts/run_frontier.py`) calls Claude Opus 5.5
  through the Claude Code command-line tool, which does not expose
  temperature or seed. Its outputs are in `runs/frontier-*`.

## Reproducing the paper

The released runs hold every model output, so the tables can be rebuilt without
a GPU or any model call. Several analysis scripts also join the outputs with the
report text or the labels, so obtain the data above first.

Script names keep the numbering of an earlier draft that had five research
questions: `rq1_*` and `rq2_*` scripts belong to the paper's RQ1 (extraction),
`rq3_*` and `rq4_*` to RQ2 (verification), and "RQ5" in docstrings is the
paper's RQ3 (labels).

| Paper | Scripts |
|---|---|
| RQ1: extraction accuracy, quotes, retrieval | `analyze.py`, `paper_numbers_v2.py`, `retrieval_screen.py`, `eval_retrieval.py`, `hybrid_compare.py`, `position_analysis.py`, `multi_diagnosis_analysis.py`, `bbten_baseline.py`, `run_frontier.py` |
| RQ2: checkers, value-in-quote check, Algorithm 1 | `run_checkers.py`, `run_extra_checkers.py`, `extra_checker_numbers.py`, `rq3_abstention.py`, `rq3_value_in_quote.py`, `vq_heldout.py`, `e2e_heldout.py`, `e2e_cancer_type.py`, `e2e_cross_judge.py`, `fpr_sensitivity.py`, `rq4_cascade.py`, `rq4_stability.py`, `calibrate_checkers.py`, `recalibration_size.py`, `vq_weight_sensitivity.py`, `vq_independent_extractor.py`, `revise_extraction.py` |
| RQ3: label audit and its validation | `audit_errors.py`, `build_label_audit.py`, `histology_icdo.py`, `histology_threshold_sensitivity.py`, `second_reviewer.py`, `open_reviewer.py`, `score_release_validation.py`, `validation_agreement.py` |
| Prostatectomy reports | `prad_analysis.py` |
| Figures | `make_figures.py` (writes `paper/figures/`) |

To rerun an extraction or a checker pass, see `--help` of
`scripts/run_extraction.py` and `scripts/run_checkers.py`, or
`scripts/run_campaign.py` for the whole matrix. Each run's `manifest.json`
records the exact configuration used, including the model fingerprint, the
prompts and the output schema. Its `git.sha` refers to the private development
repository, of which this repository is a snapshot.

## Run records

Each line of an extraction run's `records.jsonl` holds one report:
`barcode`, `project_id`, `field`, `condition` (`direct`, `cite`,
`retrieve_cite`), `model`, `gold` (the registry value, or the annotator's label
for the prostatectomy reports), `predicted`, `exact_match`, `abstained`,
`evidence` (the model's quote), `span_score` and `span_exact` (how well the
quote matches the report), `span_start` and `span_end` (offsets into the report
after whitespace is collapsed and the text lower-cased, as in
`tbv.checkers.span.normalize`), `retrieved_chunks`, `prompt_tokens`,
`context_truncated`, and `latency_s`. A checker run (`*-checkers-<run>`) adds
one column per checker, for example `nli_general`, `nli_medical`,
`judge_score`, `judge_verdict` and `judge_reason`.

### Prostatectomy quotes

The prostatectomy reports are not redistributed, so in the `*prad*` runs each
quote is stored without its text, as `evidence_segments` (stretches of the
original report given as character offsets, plus the few characters the model
wrote itself) and `evidence_sha256`. The judge's free-text reasons on these
records are left out. After step 3 above, `python scripts/restore_prad_quotes.py`
rebuilds every quote in place and checks it against its hash.

## Licenses

- **Code** (`src/`, `scripts/`, `tests/`): MIT; see `LICENSE`.
- **Outputs** (`runs/`, `results/`, `label_audit/`): CC BY 4.0; see
  `LICENSE-DATA.md`. They contain quotes from TCGA-Reports (CC BY 4.0; please
  cite Kefeli and Tatonetti, 2024) and registry values from the GDC (open
  access; acknowledge the TCGA program and the GDC, and do not use these files,
  alone or with other data, in any attempt to identify the individuals from
  whom the TCGA data were obtained).

## Citation

This release is archived on Zenodo as doi:10.5281/zenodo.25042067, and the
label audit on its own as doi:10.5281/zenodo.25042073. See `CITATION.cff`.
The article is not yet published; this section will give its reference once
it is.

## Use of AI tools

The code, the analyses and this documentation were written with Claude Opus
5.5 (Anthropic) through Claude Code, as the paper's acknowledgment discloses.
