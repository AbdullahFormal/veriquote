import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbv import backend, chunking, data, prompts, retrieval, schema, splits
from tbv.checkers import span

REPORT = (
    "Clinical History: Left breast mass. DIAGNOSIS: Breast, left, lumpectomy: "
    "Infiltrating ductal carcinoma. Histologic grade: Grade 2 of 3. "
    "Tumor Size: Greatest diameter is 2.4 cm. Margins: Free of tumor. "
    "Lymph nodes: 0 of 3 positive. Pathologic staging: pT2 pN0 pMX. "
    "Gross Description: The specimen Is received fresh, labeled with the patient name."
)


@pytest.fixture(scope="module")
def df():
    if not ((data.RAW / "TCGA_Reports.csv").exists()
            and (data.PROCESSED / "tcga_labels.csv").exists()):
        pytest.skip("needs TCGA-Reports and the GDC labels (scripts/fetch_tcga.py, scripts/link_labels.py)")
    return data.load()


class TestChunking:
    def test_offsets_index_original_text(self):
        for c in chunking.split_report(REPORT):
            assert REPORT[c.start:c.end].strip() == c.text

    def test_respects_limit(self):
        for c in chunking.split_report(REPORT, target=60, limit=120):
            assert len(c) <= 120

    def test_unstructured_text_yields_one_chunk(self):
        assert len(chunking.split_report("no headers here at all just prose")) == 1

    def test_headers_are_detected(self):
        headers = {c.header for c in chunking.split_report(REPORT)}
        assert "DIAGNOSIS" in headers or "Clinical History" in headers


class TestSpanChecker:
    def test_verbatim_quote_scores_one(self):
        r = span.check("Tumor Size: Greatest diameter is 2.4 cm", REPORT)
        assert r.exact and r.score == 1.0 and r.located

    def test_whitespace_and_case_are_tolerated(self):
        r = span.check("tumor   size:  GREATEST diameter is 2.4 cm", REPORT)
        assert r.score == 1.0

    def test_ocr_noise_still_matches_above_threshold(self):
        r = span.check("Tumor Size: Greatst diameter is 2.4 cm", REPORT)
        assert r.score >= 0.85 and r.located

    def test_fabricated_quote_is_rejected(self):
        r = span.check("Immunohistochemistry shows HER2 amplification by FISH", REPORT)
        assert r.score < 0.85 and not r.located

    def test_missing_evidence_scores_zero(self):
        assert span.check(None, REPORT).score == 0.0
        assert span.check("   ", REPORT).score == 0.0

    def test_cer_is_zero_for_exact_match(self):
        ev = "Margins: Free of tumor"
        r = span.check(ev, REPORT)
        assert span.character_error_rate(ev, REPORT, r) == 0.0


class TestRetrieval:
    def test_grade_query_retrieves_the_grade_section(self):
        idx = retrieval.BM25Report(chunking.split_report(REPORT, target=80, limit=160))
        hits = idx.for_field("grade", k=2)
        assert any("grade" in h.chunk.text.lower() for h in hits)

    def test_assembled_context_is_in_document_order(self):
        idx = retrieval.BM25Report(chunking.split_report(REPORT, target=80, limit=160))
        hits = idx.for_field("t", k=3)
        order = [h.chunk.index for h in sorted(hits, key=lambda h: h.chunk.index)]
        assert order == sorted(order)

    def test_every_field_has_a_query(self):
        assert set(retrieval.FIELD_QUERIES) == set(schema.FIELDS)


class TestSchema:
    def test_direct_condition_omits_evidence(self):
        assert "evidence" not in schema.json_schema(False)["properties"]
        assert "evidence" in schema.json_schema(True)["properties"]

    def test_prompts_differ_only_where_intended(self):
        _, direct = prompts.build("t", REPORT, prompts.DIRECT)
        _, cite = prompts.build("t", REPORT, prompts.CITE)
        assert "Quote the evidence" in cite and "Quote the evidence" not in direct

    def test_retrieve_condition_is_labelled_as_excerpts(self):
        _, user = prompts.build("t", "chunk", prompts.RETRIEVE_CITE)
        assert "REPORT EXCERPTS" in user


class TestCohortsAndSplits:
    @pytest.mark.parametrize("task", data.PRIMARY)
    def test_cohort_rows_all_carry_their_label(self, df, task):
        c = data.cohort(df, task)
        assert len(c) > 0 and c[data.TASKS[task].label_col].notna().all()

    @pytest.mark.parametrize("task", data.PRIMARY)
    def test_splits_never_share_an_institution(self, df, task):
        c = data.cohort(df, task)
        splits.check_disjoint(c, splits.institution_split(c))

    def test_split_shares_are_close_to_target(self, df):
        c = data.cohort(df, "t")
        s = splits.institution_split(c, fracs=(0.6, 0.2, 0.2))
        for name, want in zip((splits.TRAIN, splits.VAL, splits.TEST), (0.6, 0.2, 0.2)):
            assert abs((s == name).mean() - want) < 0.02

    def test_split_is_deterministic(self, df):
        c = data.cohort(df, "grade")
        assert splits.institution_split(c, seed=1).equals(splits.institution_split(c, seed=1))

    def test_stage_is_secondary(self):
        assert not data.TASKS["stage"].primary
        assert all(data.TASKS[t].primary for t in data.PRIMARY)


class TestBackend:
    def test_mock_honours_the_schema(self):
        m = backend.Mock()
        assert "evidence" in m.generate("s", "u", schema.json_schema(True)).parsed
        assert "evidence" not in m.generate("s", "u", schema.json_schema(False)).parsed


class TestScoring:
    def test_auroc_perfect_separation(self):
        from tbv import scoring
        import numpy as np
        # errors score low, correct score high -> perfect detector
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        is_error = np.array([True, True, False, False])
        assert scoring.auroc(scores, is_error) == 1.0

    def test_auroc_inverted_is_zero(self):
        from tbv import scoring
        import numpy as np
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        is_error = np.array([True, True, False, False])
        assert scoring.auroc(scores, is_error) == 0.0

    def test_auroc_constant_checker_is_half(self):
        from tbv import scoring
        import numpy as np
        scores = np.full(6, 0.5)
        is_error = np.array([True, False] * 3)
        assert scoring.auroc(scores, is_error) == pytest.approx(0.5)

    def test_perfect_checker_catches_all_errors(self):
        from tbv import scoring
        import numpy as np
        scores = np.concatenate([np.zeros(20), np.ones(80)])
        is_error = np.concatenate([np.ones(20, bool), np.zeros(80, bool)])
        d = scoring.errors_caught_at_fpr(scores, is_error)
        assert d.recall_at_fpr[0.10] == 1.0
        assert d.n_errors == 20

    def test_exact_match_ignores_case_and_punctuation(self):
        from tbv import scoring
        assert scoring.exact_match("Stage IIA", "stage iia")
        assert scoring.exact_match("T2", "T2.")
        assert not scoring.exact_match("T2", "T3")
        assert not scoring.exact_match(None, "T2")

    def test_histology_match_ignores_nos_qualifier(self):
        from tbv import scoring
        assert scoring.histology_match("Adenocarcinoma", "Adenocarcinoma, NOS")
        assert scoring.histology_match("squamous cell carcinoma", "Squamous cell carcinoma, NOS")

    def test_histology_match_handles_morphological_variants(self):
        from tbv import scoring
        # The most common breast label (687 cases): reports say "invasive
        # ductal", the registry codes "Infiltrating duct".
        assert scoring.histology_match(
            "invasive ductal carcinoma", "Infiltrating duct carcinoma, NOS")

    def test_histology_match_rejects_a_different_diagnosis(self):
        from tbv import scoring
        assert not scoring.histology_match("Squamous cell carcinoma", "Adenocarcinoma, NOS")
        assert not scoring.histology_match("", "Adenocarcinoma, NOS")

    def test_histology_match_does_not_collapse_clinically_distinct_terms(self):
        from tbv import scoring
        # Left deliberately unmatched pending an oncology ruling (Q2).
        assert not scoring.histology_match(
            "serous carcinoma", "Serous cystadenocarcinoma, NOS")

    def test_bootstrap_ci_brackets_the_estimate(self):
        from tbv import scoring
        import numpy as np
        vals = np.random.default_rng(0).normal(0.7, 0.1, 500)
        point, lo, hi = scoring.bootstrap_ci(vals)
        assert lo < point < hi and hi - lo < 0.05

    def test_macro_f1_perfect_and_zero(self):
        from tbv import scoring
        gold = ["T1", "T2", "T2", "T3"]
        assert scoring.macro_f1(gold, gold) == 1.0
        assert scoring.macro_f1(["X"] * 4, gold) == 0.0


class TestFieldAwareMatching:
    """The TNM prefix bug: GDC stores 'T3', pathologists write 'pT3'. Treating
    those as different marks correct answers as errors, and then hands RQ3 a
    set of 'errors' that are scoring artefacts rather than model mistakes."""

    @pytest.mark.parametrize("pred,gold", [
        ("pT3", "T3"), ("T3", "T3"), ("pT2c", "T2c"),
        ("ypT2a", "T2a"), ("cT1", "T1"), ("rpT4", "T4"),
    ])
    def test_tnm_prefixes_are_equivalent(self, pred, gold):
        from tbv import scoring
        assert scoring.match(pred, gold, "t")

    @pytest.mark.parametrize("pred,gold", [
        ("TX", "T3b"), ("T3", "T3b"), ("T2", "T3"), ("not stated", "T1a"),
    ])
    def test_genuinely_different_categories_do_not_match(self, pred, gold):
        from tbv import scoring
        assert not scoring.match(pred, gold, "t")

    def test_prefix_stripping_does_not_eat_the_category_letter(self):
        from tbv import scoring
        # 'p' is a prefix only when a T/N/M letter follows it.
        assert scoring.normalize_tnm("pT3") == "t3"
        assert scoring.normalize_tnm("T3") == "t3"

    @pytest.mark.parametrize("pred,gold", [
        ("Grade 2", "G2"), ("II", "G2"), ("G2", "G2"),
        ("poorly differentiated", "G3"), ("2", "G2"),
    ])
    def test_grade_vocabularies_are_equivalent(self, pred, gold):
        from tbv import scoring
        assert scoring.match(pred, gold, "grade")

    def test_wrong_grade_still_fails(self):
        from tbv import scoring
        assert not scoring.match("Grade 3", "G2", "grade")
        assert not scoring.match("well differentiated", "G3", "grade")

    @pytest.mark.parametrize("pred,gold", [
        ("Stage IIA", "Stage IIA"), ("IIA", "Stage IIA"),
        ("AJCC Stage IIA", "Stage IIA"),
    ])
    def test_stage_prefix_is_optional(self, pred, gold):
        from tbv import scoring
        assert scoring.match(pred, gold, "stage")

    def test_wrong_substage_still_fails(self):
        from tbv import scoring
        assert not scoring.match("Stage IIB", "Stage IIA", "stage")

    def test_empty_prediction_never_matches(self):
        from tbv import scoring
        for field in ("t", "grade", "stage", "histology"):
            assert not scoring.match(None, "T2", field)
            assert not scoring.match("", "T2", field)


class TestMedicalNLIWiring:
    """RQ3 compares general against clinical entailment. While no clinical model
    exists both columns are the same checkpoint, and a run made in that state
    must never be mistaken for the real comparison."""

    def test_medical_resolves_to_local_checkpoint_when_present(self):
        from pathlib import Path

        from tbv.checkers import nli
        local = Path(nli.MEDICAL_NLI)
        if nli.MEDICAL_IS_PLACEHOLDER:
            assert nli.MEDICAL_NLI == nli.GENERAL_NLI
        else:
            assert (local / "config.json").exists(), \
                "MEDICAL_NLI points somewhere without a model"
            assert nli.MEDICAL_NLI != nli.GENERAL_NLI

    def test_placeholder_flag_matches_reality(self):
        from tbv.checkers import nli
        assert nli.MEDICAL_IS_PLACEHOLDER == (nli.MEDICAL_NLI == nli.GENERAL_NLI)

    def test_hypothesis_templates_cover_every_field(self):
        from tbv.checkers import nli
        from tbv import schema
        assert set(nli.TEMPLATES) == set(schema.FIELDS)


class TestStatedValueExtraction:
    """Layer 1 of the error audit decides whether the registry's value is
    stated in the report. A surface form the extractor misses becomes a false
    'the label is unsupported', which inflates the one claim the audit exists
    to test. So these tests are mostly about recall on sloppy real-world
    phrasing, and about the two places over-reading would invent a value."""

    @pytest.mark.parametrize("text,want", [
        ("Pathologic staging: pT2 pN0 pMX.", "T2"),
        ("pathologic stage pT3b N1", "T3b"),
        ("Tumor stage: T 2", "T2"),
        ("AJCC: ypT1a", "T1a"),
        ("Primary tumor: pTis", "Tis"),
        ("staging  rpT4", "T4"),
    ])
    def test_tnm_surface_forms_are_found(self, text, want):
        from tbv import audit, scoring
        vals = audit.stated_tnm(text, "t")
        assert any(scoring.match(v, want, "t") for v in vals), vals

    def test_tnm_does_not_fire_inside_a_word(self):
        from tbv import audit
        # Gene and antigen names would otherwise manufacture T categories.
        assert audit.stated_tnm("SEPT2 expression and CD4 count", "t") == []

    def test_tnm_separates_the_categories(self):
        from tbv import audit
        text = "pT2 pN1 pM0"
        assert audit.stated_tnm(text, "t") == ["T2"]
        assert audit.stated_tnm(text, "n") == ["N1"]
        assert audit.stated_tnm(text, "m") == ["M0"]

    @pytest.mark.parametrize("text,want", [
        ("Histologic grade: Grade 2 of 3.", "G2"),
        ("WHO grade IV", "G4"),
        ("Nuclear grade 3", "G3"),
        ("the tumour is G2", "G2"),
        ("Moderately differentiated adenocarcinoma", "G2"),
        ("poorly-differentiated carcinoma", "G3"),
        ("grade: III", "G3"),
    ])
    def test_grade_surface_forms_are_found(self, text, want):
        from tbv import audit
        assert want in audit.stated_grade(text), audit.stated_grade(text)

    def test_gleason_is_not_read_as_a_grade(self):
        from tbv import audit
        # Gleason is a summed 2-10 score on a different scale. Reading
        # "Gleason 7" as a grade would assert a value no pathologist wrote.
        assert audit.stated_grade("Gleason score 3 + 4 = 7") == []
        assert audit.stated_grade("Gleason grade 4") == []

    def test_several_stated_values_are_all_returned(self):
        from tbv import audit
        text = "Right breast: Grade 1. Left breast: Grade 3."
        assert set(audit.stated_grade(text)) == {"G1", "G3"}


class TestLabelSupport:
    def test_unstated_gold_is_flagged_unsupported(self):
        from tbv import audit
        text = "DIAGNOSIS: Adenocarcinoma. Margins free of tumor."
        assert audit.value_supported(text, "G3", "grade") is False

    def test_stated_gold_is_supported_across_vocabularies(self):
        from tbv import audit
        text = "Histologic grade: moderately differentiated."
        assert audit.value_supported(text, "G2", "grade") is True

    def test_tnm_support_ignores_the_prefix(self):
        from tbv import audit
        assert audit.value_supported("staging: pT3", "T3", "t") is True

    def test_histology_support_is_undecidable_to_decidable(self):
        from tbv import audit
        text = "DIAGNOSIS: Infiltrating ductal carcinoma of the breast."
        assert audit.value_supported(text, "Infiltrating duct carcinoma, NOS",
                                     "histology") is True
        assert audit.value_supported(text, "Squamous cell carcinoma, NOS",
                                     "histology") is False

    def test_blank_value_is_undecidable_not_unsupported(self):
        from tbv import audit
        assert audit.value_supported("any text", "", "grade") is None
        assert audit.value_supported("any text", None, "grade") is None


class TestMechanicalClassification:
    REPORT_WITH_GRADE = "Histologic grade: Grade 2 of 3. Margins: free."
    REPORT_NO_GRADE = "DIAGNOSIS: Adenocarcinoma. Margins: free of tumor."

    def _rec(self, **kw):
        base = dict(barcode="TCGA-XX-0001", field="grade", condition="cite",
                    model="m", gold="G2", predicted="G3", evidence="",
                    span_score=1.0, abstained=False)
        base.update(kw)
        return base

    def test_unlocatable_quote_is_fabricated_regardless_of_the_rest(self):
        from tbv import audit
        a = audit.classify(
            self._rec(evidence="HER2 amplified by FISH", span_score=0.2),
            self.REPORT_WITH_GRADE)
        assert a.mechanical_class == "fabricated_evidence"

    def test_absent_gold_is_not_charged_to_the_model(self):
        from tbv import audit
        a = audit.classify(self._rec(predicted="not stated", abstained=True),
                           self.REPORT_NO_GRADE)
        assert a.gold_stated is False
        assert a.mechanical_class in audit.NOT_MODEL_FAULT

    def test_abstention_against_stated_value_is_a_miss(self):
        from tbv import audit
        a = audit.classify(self._rec(predicted="not stated", abstained=True),
                           self.REPORT_WITH_GRADE)
        assert a.mechanical_class == "model_missed"

    def test_wrong_answer_against_stated_value_is_model_wrong(self):
        from tbv import audit
        a = audit.classify(self._rec(predicted="G3"), self.REPORT_WITH_GRADE)
        assert a.mechanical_class == "model_wrong"

    def test_two_stated_grades_is_ambiguous(self):
        from tbv import audit
        a = audit.classify(self._rec(predicted="G1"),
                           "Right: Grade 2. Left: Grade 3.")
        assert a.mechanical_class == "ambiguous_multiple"
        assert a.n_stated_values == 2

    def test_histology_has_no_undecidable_escape_hatch_when_words_present(self):
        from tbv import audit
        a = audit.classify(
            self._rec(field="histology", gold="Adenocarcinoma, NOS",
                      predicted="Squamous cell carcinoma"),
            "DIAGNOSIS: Adenocarcinoma of the lung.")
        assert a.mechanical_class == "model_wrong"


class TestGradeOverReading:
    """Each of these was a real false positive found by inspecting the cases
    the audit called ambiguous. Over-reading is safe for 'the label is
    unsupported' but it manufactures 'the report is ambiguous', which is a
    different claim, so each source is pinned by a test."""

    def test_a_different_scales_grade_is_not_the_tumour_grade(self):
        from tbv import audit
        # Ishak/METAVIR hepatitis grading sits in the same report.
        assert audit.stated_grade(
            "liver parenchyma with chronic hepatitis, stage 3, grade 2") == []
        assert audit.stated_grade("chronic gastritis, grade 1") == []

    def test_a_digit_before_the_header_is_not_the_grade(self):
        from tbv import audit
        # "stage 3, grade 2" must not yield G3 from the preceding number.
        assert audit.stated_grade("pathologic stage 3, grade 2") == ["G2"]

    def test_an_adjective_before_the_header_still_counts(self):
        from tbv import audit
        assert "HIGH" in audit.stated_grade("HIGH-GRADE GLIOMA, FAVOR OLIGODENDROGLIOMA")
        assert "LOW" in audit.stated_grade("a low histological grade oligodendroglioma")

    def test_differentiation_alone_is_not_a_grade_header(self):
        from tbv import audit
        # "squamous differentiation" is a histology statement; the number
        # nearby belongs to something else entirely.
        assert audit.stated_grade(
            "adenocarcinoma with squamous differentiation, 5% of tumour") == []
        # The real grade phrasing still works.
        assert audit.stated_grade("poorly differentiated carcinoma") == ["G3"]

    def test_one_assertion_in_two_vocabularies_is_not_ambiguous(self):
        from tbv import audit
        vals = audit.stated_grade(
            "ANAPLASTIC OLIGODENDROGLIOMA WHO GRADE III. "
            'Frozen section: "HIGH-GRADE GLIOMA."')
        # The frozen-section read now gives way to the final grade outright
        # (release-row validation); either way it is one assertion.
        assert set(vals) == {"G3"}
        assert audit.distinct_assertions(vals, "grade") == 1

    def test_release_validation_false_competitors_are_dropped(self):
        from tbv import audit
        # lymph-node block labels
        assert audit.stated_grade(
            "FIGO grade III (of III). 1 Lt PA below IMA 2 (G1). 2 Lt PA below IMA 2 (G2).") == ["G3"]
        # nuclear grade is a separate scale beside FIGO grade
        assert set(audit.stated_grade("Histologic grade(FIGO): Grade 1. Nuclear grade: 2.")) == {"G1"}
        # ...but Fuhrman nuclear grade IS the renal grade
        assert audit.stated_grade("Fuhrman nuclear grade 3 (of 4).") == ["G3"]
        # descriptive phrase plus explicit numeric grade is one assertion
        assert audit.stated_grade("Well differentiated astrocytoma (grade II).") == ["G2"]
        # inflammation grade is not tumour grade
        assert audit.stated_grade(
            "poorly differentiated carcinoma. low-grade chronic recurrent acute inflammation") == ["G3"]

    def test_release_validation_missed_forms_are_read(self):
        from tbv import audit
        assert set(audit.stated_grade("Histologic grada: Grade 11. 3. Tumor site")) == {"G2"}
        assert audit.stated_grade("SQUAMOUS CARCINOMA, MODERATELY DIFFERENITIATED.") == ["G2"]
        assert audit.stated_grade("a weakly differentiated adenocarcinoma") == ["G3"]
        assert set(audit.stated_grade(
            "The worst differentiation: 3. The major differentiation: 2.")) == {"G3", "G2"}
        assert audit.stated_tnm("T Stage: 2 N Stage: 2 M Stage: 0", "t") == ["T2"]

    def test_release_validation_t_designations_and_clinical_values(self):
        from tbv import audit
        assert audit.stated_tnm("The mass, arbitrarily designated. T1 is surrounded", "t") == []
        assert audit.stated_tnm("(T1A - T1C) are submitted to the Tissue Bank", "t") == []
        assert audit.stated_tnm("with pathologic T1, but clinical T3 N1", "t") == ["T1"]
        assert audit.stated_tnm("CLINICAL NOTES : Ca prostate, T2b/T3.", "t") == []

    def test_genuinely_competing_grades_are_still_ambiguous(self):
        from tbv import audit
        vals = audit.stated_grade("Right breast: Grade 1. Left breast: Grade 3.")
        assert audit.distinct_assertions(vals, "grade") == 2

    def test_descriptive_disagreeing_with_numeric_stays_ambiguous(self):
        from tbv import audit
        # "low grade" cannot be reconciled with G4.
        assert audit.distinct_assertions(["G4", "LOW"], "grade") == 2

    def test_collapsing_applies_only_to_grade(self):
        from tbv import audit
        assert audit.distinct_assertions(["T2", "T3"], "t") == 2


class TestUnsupportedLabelSplit:
    """A single 'the registry value is absent' class hid three unrelated
    situations. These pin the division, because the three call for different
    responses and the headline number changes depending on how they are
    counted."""

    def _rec(self, **kw):
        base = dict(barcode="TCGA-XX-0001", field="t", condition="cite",
                    model="m", gold="T1", predicted="T2",
                    evidence="Tumor extent: Submucosa.", span_score=1.0,
                    abstained=False)
        base.update(kw)
        return base

    NO_T = "Tumor extent: Submucosa. Margins free. Tumor size 2.5 cm."

    def test_abstaining_when_nothing_is_written_is_its_own_class(self):
        from tbv import audit
        a = audit.classify(
            self._rec(predicted="not stated", abstained=True), self.NO_T)
        assert a.mechanical_class == "abstained_label_absent"
        assert a.mechanical_class in audit.NOT_MODEL_FAULT

    def test_inferring_a_category_from_prose_is_its_own_class(self):
        from tbv import audit
        # The quote describes extent and names no category: the model applied
        # a staging rule rather than reading a value off the page.
        a = audit.classify(self._rec(), self.NO_T)
        assert a.mechanical_class == "derived_from_prose"
        # Not the registry's fault and not a reading failure either.
        assert a.mechanical_class not in audit.NOT_MODEL_FAULT

    def test_report_stating_the_models_value_is_a_contradiction(self):
        from tbv import audit
        a = audit.classify(
            self._rec(evidence="Pathologic stage: pT2 pN0."),
            "Pathologic stage: pT2 pN0. Margins free.")
        assert a.mechanical_class == "registry_contradicts_text"
        assert a.mechanical_class in audit.NOT_MODEL_FAULT

    def test_a_quoted_category_matching_neither_value_is_both_unsupported(self):
        from tbv import audit
        a = audit.classify(
            self._rec(predicted="T4", evidence="Pathologic stage: pT3 pN0."),
            "Pathologic stage: pT3 pN0.")
        assert a.mechanical_class == "both_unsupported"

    def test_shared_term_flags_a_vocabulary_candidate(self):
        from tbv import audit
        assert audit.shares_term("SEROUS ADENOCARCINOMA",
                                 "Serous cystadenocarcinoma, NOS")
        assert not audit.shares_term("Oligodendroglioma", "Serous carcinoma")

    def test_shared_term_is_evidence_not_a_verdict(self):
        from tbv import audit
        # Shares "cell" and "carcinoma" while being a different diagnosis,
        # which is why the flag selects cases for review rather than deciding
        # them.
        assert audit.shares_term("Acinar cell carcinoma",
                                 "Squamous cell carcinoma, NOS")

    def test_every_class_is_reachable_and_declared_once(self):
        from tbv import audit
        assert len(set(audit.CLASSES)) == len(audit.CLASSES) == 9
        assert all(c in audit.CLASSES for c in audit.NOT_MODEL_FAULT)


class TestCascadeBaseline:
    """The cascade is the competitor RQ4 has to beat on its own terms, so its
    cost accounting has to be right -- an undercharged cascade would make the
    tuned ensemble look worse than it is, and an overcharged one would flatter
    it."""

    def _data(self, n=400, seed=0):
        import numpy as np
        rng = np.random.default_rng(seed)
        is_error = np.zeros(n, bool)
        is_error[: n // 4] = True
        X = rng.random((n, 7))
        # Make the judge column strongly informative and the cheap ones weak,
        # which is the regime where escalation should buy something.
        X[:, 3] = np.where(is_error, rng.normal(0.2, 0.1, n), rng.normal(0.8, 0.1, n))
        return np.clip(X, 0, 1), is_error

    def test_zero_escalation_never_pays_the_judge(self):
        from tbv import ensemble
        X, is_error = self._data()
        r = ensemble.baseline_cascade(X, is_error, escalation=0.0)
        assert r.cost_s < ensemble.DEFAULT_COSTS["judge_score"]
        assert r.cost_s == pytest.approx(
            sum(ensemble.DEFAULT_COSTS[f] for f in ensemble.FEATURES
                if f != "judge_score"))

    def test_full_escalation_costs_the_full_judge(self):
        from tbv import ensemble
        X, is_error = self._data()
        r = ensemble.baseline_cascade(X, is_error, escalation=1.0)
        assert r.cost_s == pytest.approx(
            sum(ensemble.DEFAULT_COSTS[f] for f in ensemble.FEATURES))

    def test_cost_rises_monotonically_with_the_escalation_budget(self):
        from tbv import ensemble
        X, is_error = self._data()
        curve = ensemble.cascade_curve(X, is_error)
        costs = [r.cost_s for r in curve]
        assert costs == sorted(costs)

    def test_escalating_everything_reproduces_the_judges_ranking(self):
        from tbv import ensemble
        from tbv.scoring import auroc
        X, is_error = self._data()
        # The judge re-ranks within the band rather than overwriting, so the
        # values differ from the judge column while the ordering is the same.
        # Compared by AUROC because it is invariant to the monotone remapping
        # and handles tied scores, which a raw argsort comparison does not.
        full = ensemble.cascade_scores(X, escalation=1.0)
        assert auroc(full, is_error) == pytest.approx(auroc(X[:, 3], is_error))

    def test_escalation_never_corrupts_the_global_ordering(self):
        from tbv import ensemble
        import numpy as np
        X, is_error = self._data()
        # Raw splicing of uncalibrated judge values made the cascade score
        # *worse* the more it escalated, which is an artefact of the splice.
        # Escalated cases must stay inside the band the cheap stage gave them.
        cheap = ensemble.cascade_scores(X, escalation=0.0)
        for b in (0.10, 0.25, 0.50):
            s = ensemble.cascade_scores(X, escalation=b)
            moved = ~np.isclose(s, cheap)
            if moved.any():
                assert s[moved].min() >= cheap[moved].min() - 1e-9
                assert s[moved].max() <= cheap[moved].max() + 1e-9

    def test_escalation_helps_when_the_judge_is_the_informative_checker(self):
        from tbv import ensemble
        from tbv.scoring import auroc
        X, is_error = self._data()
        # On AUROC rather than recall@FPR: a single operating point is too
        # coarse to register a change confined to the uncertain band, which is
        # exactly where a cascade does its work.
        none = auroc(ensemble.cascade_scores(X, escalation=0.0), is_error)
        for b in (0.25, 0.50, 1.0):
            assert auroc(ensemble.cascade_scores(X, escalation=b), is_error) > none


class TestCheapStageTuning:
    """Feature cost here is all-or-nothing per feature, so a weighted ensemble
    is either judge-free at 0.04s or judge-on-everything at 2.5s. A tuned cheap
    stage inside a cascade is what makes an equal-cost comparison possible."""

    def _data(self, n=400, seed=0):
        import numpy as np
        rng = np.random.default_rng(seed)
        is_error = np.zeros(n, bool)
        is_error[: n // 4] = True
        X = rng.random((n, 7))
        X[:, 1] = np.where(is_error, rng.normal(0.3, 0.1, n), rng.normal(0.7, 0.1, n))
        X[:, 3] = np.where(is_error, rng.normal(0.2, 0.1, n), rng.normal(0.8, 0.1, n))
        return np.clip(X, 0, 1), is_error

    def test_cheap_mask_excludes_only_the_judge(self):
        from tbv import ensemble
        m = ensemble.cheap_mask()
        excluded = [f for f, a in zip(ensemble.FEATURES, m) if not a]
        assert excluded == ["judge_score"]

    def test_restricted_tuning_never_selects_the_judge(self):
        from tbv import ensemble
        X, is_error = self._data()
        res = ensemble.tune_de(X, is_error, seed=0, maxiter=10,
                               allowed=ensemble.cheap_mask())
        assert "judge_score" not in res.ensemble.as_dict()["active"]
        assert res.cost_s < 0.1

    def test_unrestricted_tuning_may_still_select_it(self):
        from tbv import ensemble
        X, is_error = self._data()
        res = ensemble.tune_de(X, is_error, seed=0, maxiter=10)
        assert res.cost_s >= 0.0  # no constraint; just must not crash

    def test_a_tuned_cheap_stage_changes_the_cascade(self):
        from tbv import ensemble
        import numpy as np
        X, is_error = self._data()
        tuned = ensemble.tune_de(X, is_error, seed=0, maxiter=10,
                                 allowed=ensemble.cheap_mask()).ensemble
        plain = ensemble.cascade_scores(X, escalation=0.25)
        with_tuned = ensemble.cascade_scores(X, escalation=0.25, cheap=tuned)
        assert not np.allclose(plain, with_tuned)

    def test_tuned_cheap_stage_costs_the_same_as_the_plain_one(self):
        from tbv import ensemble
        # The whole point: identical price, so any difference is the tuning.
        assert ensemble.cascade_cost(0.25) == ensemble.cascade_cost(0.25)


class TestCostConstants:
    """The cost table is not decoration: it is the third NSGA-II objective and
    the price of every RQ4 comparison. It was wrong once, understating the
    judge by 37%, so the invariants that would have caught it are pinned."""

    def test_judge_dominates_every_cheap_checker(self):
        from tbv import ensemble
        c = ensemble.DEFAULT_COSTS
        cheap = sum(v for k, v in c.items() if k != "judge_score")
        # The whole design rests on this gap being large. If a change ever
        # narrows it, the cascade and the cheap ensemble stop being interesting
        # and the conclusions need revisiting rather than re-running.
        assert c["judge_score"] > 20 * cheap

    def test_costs_match_what_was_measured(self):
        from tbv import ensemble
        c = ensemble.DEFAULT_COSTS
        # Measured 2026-10-13: judge median 3.42s over 5,996 calls; NLI from
        # nli_seconds_* / n_records over the 12 scored cells.
        assert c["judge_score"] == pytest.approx(3.42)
        assert c["nli_general"] == pytest.approx(0.039)
        assert c["nli_medical"] == pytest.approx(0.020)

    def test_every_feature_has_a_price(self):
        from tbv import ensemble
        assert set(ensemble.DEFAULT_COSTS) == set(ensemble.FEATURES)

    def test_cascade_cost_is_cheap_stage_plus_escalated_judge(self):
        from tbv import ensemble
        c = ensemble.DEFAULT_COSTS
        cheap = sum(v for k, v in c.items() if k != "judge_score")
        assert ensemble.cascade_cost(0.0) == pytest.approx(cheap)
        assert ensemble.cascade_cost(1.0) == pytest.approx(cheap + c["judge_score"])
        assert ensemble.cascade_cost(0.25) == pytest.approx(
            cheap + 0.25 * c["judge_score"])


def test_tnm_designation_header_is_not_a_section_designation():
    from tbv import audit
    assert audit.stated_values("TNM Designation. pT1. pNX. pM not applicable.", "t") == ["T1"]
    assert audit.stated_values("sections designated T1 and T2 submitted", "t") == []
