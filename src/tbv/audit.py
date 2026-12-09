"""Error-cause analysis for RQ5, without an LLM in the paper-critical path.

The study argues that model output needs verification before anyone trusts it.
If the audit of the model's errors were itself produced by a model, with no
independent check, the argument closes on itself. So the audit is built in two
layers:

  Layer 1 (this module) is deterministic. It asks a question that can be
  answered by string matching alone: **is the registry's value actually stated
  anywhere in the report?** That single question separates the two explanations
  for an error that matter most, and it separates them without judgement.

      gold value absent from the report
          The pathologist never wrote it. The model could not have read it.
          The registry knows it from somewhere else -- a synoptic form, a later
          resection, a tumour board. Scoring this as a model error is a
          category mistake, and it is the F10 claim.

      gold value present in the report
          The text supports the registry and the model still got it wrong.
          A genuine extraction failure, whatever the proximate cause.

  Layer 2 (scripts/audit_errors.py, optional) asks a model for the finer cause
  -- negation, staging convention, specimen confusion -- but only for cases
  Layer 1 has already classified as genuine failures. It never decides whether
  a label is supported.

Extraction of stated values is deliberately **recall-oriented**: every surface
form a pathologist might plausibly use is matched, including sloppy and
OCR-damaged ones. The asymmetry is on purpose. A missed surface form would
produce a false "the label is unsupported", which inflates exactly the claim
this module exists to establish, so the error budget is spent in the safe
direction. `gold_stated=False` means the liberal extractor found nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from . import scoring

# --------------------------------------------------------------------------
# Stated-value extraction, per field
# --------------------------------------------------------------------------

# TNM as pathologists actually write it, OCR damage included.
#
#   prefix    c/p/y/r/a, optionally doubled ("ypT2"), optionally absent
#   letter    T, N or M
#   in situ   "Tis", written solid. A space is not allowed here, because
#             "the T is 2" would otherwise parse as Tis and manufacture a
#             category nobody asserted -- the largest single source of false
#             positives in the first version of this extractor.
#   value     a digit, X, or the OCR confusions l->1 and O->0, which are
#             frequent in this corpus ("pTla" for pT1a)
#   substage  a/b/c/d, optionally with the further digit used in cervical
#             staging ("T1b1")
#
# The trailing guard rejects a match followed by a run of lowercase letters,
# which is what separates "T1a" in "pT1aN0" from the "T l" in "T lymphocytes".
_TNM_TOKEN = re.compile(
    r"(?<![A-Za-z])"
    r"(?P<prefix>[cpyra]{0,3})"
    r"(?P<letter>[TNM])"
    r"(?:"
    r"(?P<insitu>is)"
    r"|"
    r"[\s:=_-]{0,2}(?P<value>[0-4lOo]|[Xx])(?P<sub>[a-dA-D]\d?)?"
    r")"
    # A further digit means a code, not a category: SNOMED "T-24100" is a
    # topography code and must not read as T2 (found in the audit validation).
    r"(?![0-9])"
    r"(?![a-z]{3})"
)

_OCR_DIGIT = {"l": "1", "O": "0", "o": "0"}

# Form text that lists categories as options rather than asserting one:
# "Tumor Thickness (pT1 and pT2 tumors)". A parenthetical naming two or more
# categories of the same letter joined by and/or is blanked before scanning.
_OPTION_LIST = re.compile(r"\([^()]{0,80}\)")
_OPTION_JOIN = re.compile(r"\b(?:and|or)\b", re.IGNORECASE)


def _mask_option_lists(text: str, want: str) -> str:
    def blank(m: re.Match) -> str:
        inner = m.group(0)
        hits = [t for t in _TNM_TOKEN.finditer(inner) if t.group("letter").upper() == want]
        if len(hits) >= 2 and _OPTION_JOIN.search(inner):
            return " " * len(inner)
        return inner
    return _OPTION_LIST.sub(blank, text)


def stated_tnm(text: str, letter: str) -> list[str]:
    """Every T (or N, or M) category asserted anywhere in the report."""
    return [v for v, _, _ in tnm_hits(text, letter)]


# Specimen designations and section keys, not categories: "the mass,
# arbitrarily designated T1", "(T1A - T1C) are submitted", "Summary of sections.
# T1 tumor near the stapled margin. T2- tumor far ..." (release validation).
# "TNM Designation: pT1" is a staging header, not a section designation.
_TNM_DESIGNATION_BEFORE = re.compile(r"(?<!TNM\s)(?<!TNM)designat\w*\s*\W{0,3}$|sections?\W{0,3}$", re.IGNORECASE)
_TNM_DESIGNATION_AFTER = re.compile(
    r"^[^.]{0,20}\bsubmitted\b|^\W{0,3}tumou?r\s+(?:near|far|adjacent)", re.IGNORECASE)
# Synoptic form fields: "T Stage: 2", "N Stage: 0".
_TNM_STAGE_FIELD = re.compile(r"\b(?P<letter>[TNM])\s*Stage\s*[:=]\s*(?P<value>[0-4X])\b(?!\.\d)")


def _clinical_context(text: str, start: int) -> bool:
    """True where the nearest preceding staging qualifier is 'clinical':
    "pathologic T1, but clinical T3", "CLINICAL NOTES : Ca prostate, T2b/T3".
    The registry records pathologic T, so clinical values do not compete."""
    lb = text[max(0, start - 40):start].lower()
    ci, pi = lb.rfind("clinical"), lb.rfind("patholog")
    return ci >= 0 and ci > pi


def tnm_hits(text: str, letter: str) -> list[tuple[str, int, int]]:
    """As `stated_tnm`, with character offsets into `text` (the option-list
    mask preserves length, so offsets refer to the original report)."""
    want = letter.upper()
    out: list[tuple[str, int, int]] = []
    text = _mask_option_lists(text, want)
    for m in _TNM_STAGE_FIELD.finditer(text):
        if m.group("letter") == want:
            out.append((f"{want}{m.group('value').upper()}", m.start(), m.end()))
    for m in _TNM_TOKEN.finditer(text):
        if m.group("letter").upper() != want:
            continue
        if _TNM_DESIGNATION_BEFORE.search(text[max(0, m.start() - 30):m.start()]) or \
                _TNM_DESIGNATION_AFTER.search(text[m.end():m.end() + 30]):
            continue
        if not m.group("prefix") and _clinical_context(text, m.start()):
            continue
        if m.group("insitu"):
            out.append((f"{want}is", m.start(), m.end()))
            continue
        v = m.group("value")
        # OCR 'O' for zero is trusted only where the token is unmistakably a
        # category: after a c/p/y/r/a prefix ("pTO") or run into the next
        # category ("TONO"). Otherwise the plain word "TO" ("CONFINED TO
        # KIDNEY") reads as T0, which the validation found repeatedly.
        if v in "Oo" and not m.group("prefix"):
            # must run straight into another category ("TONO", "TONX"), not
            # into a word ("TONGUE", "TONSIL")
            if not re.match(r"[NMnm][0-3OoXx]", text[m.end():m.end() + 2]):
                continue
        v = _OCR_DIGIT.get(v, v.upper())
        out.append((f"{want}{v}{(m.group('sub') or '').lower()}", m.start(), m.end()))
    return out


# Grade is asserted in two different vocabularies and the registry uses both.
# Numeric: "Grade 2", "G2", "WHO grade IV". Descriptive: "high grade",
# "moderately differentiated". Rather than force one into the other -- which is
# a clinical call belonging to the oncology advisor (Q2, D11) -- both are
# returned as written and reconciled only by the support test below, which is
# deliberately the more liberal of the two.
# Only "grade" itself anchors a numeric value. A bare "differentiation" does
# not: "adenocarcinoma with squamous differentiation" and "neuroendocrine
# differentiation" are statements about histology, and treating them as grade
# headers pulled in whatever number happened to be nearby. The real grade
# phrasing -- "poorly differentiated" -- is matched by _GRADE_DIFF instead.
_GRADE_HEADER = re.compile(r"\bgrad\w{0,3}\b", re.IGNORECASE)
# (_GRADE_VALUE is defined below, with the OCR roman-numeral forms.)
# Only descriptive words count when they *precede* the header. A digit before
# "grade" belongs to a different scale far more often than to the grade itself
# -- "chronic hepatitis, stage 3, grade 2" yielded a spurious G3 this way.
_GRADE_ADJECTIVE = re.compile(
    r"\b(low|high|intermediate|well|moderately|poorly|un)\b", re.IGNORECASE)

# Grading scales that are not tumour grade. Each has its own "grade N"
# phrasing in these reports and none of them answers the registry's question.
_OTHER_SCALE = re.compile(
    r"gleason|hepatitis|gastritis|esophagitis|inflammat|fibrosis|steatosis"
    r"|dysplasia|nuclear\s+atypia|ishak|metavir|reflux"
    # Precursor lesions have their own grades: "high grade squamous
    # intraepithelial lesion (CIN II)", "DCIS, nuclear grade 2", "high grade PIN".
    r"|intraepithelial|\bCIN\b|\bPIN\b|\bHSIL\b|\bLSIL\b|in[\s-]situ|\bDCIS\b|\bLCIS\b"
    # Non-tumour grading in synoptic forms ("Non-neoplastic Grade: 3-4 (Ash ...)").
    r"|non-?neoplastic",
    re.IGNORECASE,
)
_GRADE_SHORT = re.compile(r"\bG\s?(?P<value>[1-4X])\b")
# Specimen labels, not grades: "Labeled G1", "cassette (G1)", "block G2", and
# section keys "Lt PA below IMA 2 (G1)", "G1 - five lymph node candidates",
# "G1. Anterior supracervical resection margin", "G1, one lymph node bisected".
_SPECIMEN_LABEL = re.compile(
    r"label|cassette|block|slide|container|\bjar\b|section|\bkey\b|\bIMA\b|lymph|node|level"
    r"|\b\d+\s*\(?$",
    re.IGNORECASE)
_SPECIMEN_FOLLOW = re.compile(
    r"^\)?\s*[-.,:]?\s*(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
    r"(?:whole|bisected|possible|lymph|representative|sections?|fragments?)"
    r"|^\)?\s*[-.,:]\s*(?:anterior|posterior|left|right|superior|inferior|tumou?r|margin|normal"
    r"|representative|lymph|uninvolved|ovary|tube|cervix|uterus|endometrium)",
    re.IGNORECASE)
# Scale definitions printed in forms: "(Ash for TCCa grades 1-4)".
_SCALE_DEFINITION = re.compile(r"\([^()]{0,60}\bgrades\b[^()]{0,40}\)", re.IGNORECASE)
# Preliminary reads superseded by the final diagnosis.
_PRELIMINARY = re.compile(
    r"frozen|intra-?\s?operative|smears?\b|\bFS\b|FS/DX|preliminary|touch\s+prep", re.IGNORECASE)
_PRIMARY_SCALE = re.compile(r"figo|histolog|nottingham|elston|\bwho\b|edmondson", re.IGNORECASE)
# OCR routinely drops a period into the middle of this phrase
# ("moderately. differentiated") and misspells it ("differenitiated"), so
# punctuation is allowed between the words and the stem is loose. A second
# word is a range ("well to moderately", "moderately well differentiated").
# "weakly differentiated" is the translated form of poorly differentiated.
_GRADE_DIFF = re.compile(
    r"\b(?P<value>well|moderately|poorly|weakly|un)[\s.,-]*"
    r"(?:(?:to[\s.,-]*)?(?P<second>well|moderately|poorly)?\w*[\s.,-]*)?differ\w{0,4}tiated\b",
    re.IGNORECASE,
)
# Hepatocellular reports give two values: "The worst differentiation: 3. The
# major differentiation: 2." Both are stated.
_ES_DIFFERENTIATION = re.compile(
    r"\b(?:worst|major)\s+differentiation\s*[:.]?\s*(I{1,3}V?|IV|[1-4])\b", re.IGNORECASE)
# A range after a grade header states both ends: "nuclear grade 2-3",
# "Grade 3-4 out of 4". Reading only the first end turned genuinely ambiguous
# reports into "registry contradicts text" (found in the audit validation).
_GRADE_RANGE = re.compile(
    r"\b(0?[1-4]|I{1,3}V?|IV)\s*(?:-|–|to)\s*(0?[1-4]|I{1,3}V?|IV)\b", re.IGNORECASE)
_GLEASON = re.compile(r"gleason", re.IGNORECASE)

_GRADE_TOKENS = {
    "1": "G1", "01": "G1", "i": "G1", "well": "G1",
    "2": "G2", "02": "G2", "ii": "G2", "moderately": "G2",
    "3": "G3", "03": "G3", "iii": "G3", "poorly": "G3", "weakly": "G3",
    "4": "G4", "04": "G4", "iv": "G4", "un": "G4",
    "x": "GX",
    "low": "LOW", "high": "HIGH", "intermediate": "INTERMEDIATE",
    # OCR renderings of roman numerals ("Grade 11" for II, "Il", "lll")
    "11": "G2", "il": "G2", "li": "G2", "ll": "G2",
    "111": "G3", "ill": "G3", "lll": "G3", "lil": "G3", "iil": "G3",
}
_GRADE_VALUE = re.compile(
    r"\b(0?[1-4]|111|11|I{1,3}V?|IV|X|[Il]{2,3}"
    r"|low|high|intermediate"
    r"|well|moderately|poorly|un)\b",
    re.IGNORECASE,
)

# How many characters after a "grade" header a value may appear in. Real
# headers put it within a few ("Histologic grade (if applicable): 3 (of 4,
# Fuhrman classification)"); a wider window starts reading the next sentence.
_GRADE_WINDOW = 45


def stated_grade(text: str) -> list[str]:
    """Every grade asserted anywhere in the report (see `grade_hits`)."""
    return [v for v, _, _ in grade_hits(text)]


def grade_hits(text: str) -> list[tuple[str, int, int]]:
    """Every grade asserted anywhere in the report.

    Implemented as a header scan plus a local value scan rather than one
    regex. The surface forms in this corpus are too varied for a single
    pattern -- "Grade/Differentiation. III", "Histologic Graden 02.",
    "Histologic grade (if applicable): 3 (of 4)" -- and each attempt to widen
    one regex to cover another form lost a case it already had.

    Two precedence rules follow the collection (both from the release-row
    validation): a nuclear grade gives way to a FIGO/histologic/WHO grade in
    the same report, except Fuhrman, which IS the renal grade; and values read
    in frozen-section or smear context give way to any value outside it.
    """
    text = _SCALE_DEFINITION.sub(lambda m: " " * len(m.group(0)), text)
    hits: list[tuple[str, int, int, str]] = []   # value, start, end, kind

    def kind_of(pos: int, header_start: int | None = None) -> str:
        lb = text[max(0, pos - 150):pos]
        pre = list(_PRELIMINARY.finditer(lb))
        # preliminary unless a final diagnosis intervenes between the frozen /
        # smear note and this value
        if pre and not re.search(r"final|diagnosis\s*:", lb[pre[-1].end():], re.IGNORECASE):
            return "prelim"
        if header_start is not None:
            lb = text[max(0, header_start - 25):header_start].lower()
            if "nuclear" in lb and "fuhrman" not in text[max(0, header_start - 40):header_start + 40].lower():
                return "nuclear"
            if _PRIMARY_SCALE.search(text[max(0, header_start - 25):header_start + 6]):
                return "primary"
        return "plain"

    for h in _GRADE_HEADER.finditer(text):
        # Gleason is a summed 2-10 score; hepatitis, gastritis, dysplasia and
        # precursor lesions have their own grades. Reading any of them as
        # tumour grade asserts a value the pathologist did not write about
        # the tumour.
        if _OTHER_SCALE.search(text[max(0, h.start() - 45):h.start() + 45]):
            continue
        window = text[h.end():h.end() + _GRADE_WINDOW]
        after = _GRADE_VALUE.search(window)
        k = kind_of(h.start(), h.start())
        if after:
            a0 = h.end() + after.start(1)
            hits.append((_GRADE_TOKENS.get(after.group(1).lower(), ""), a0, h.end() + after.end(1), k))
            rng = _GRADE_RANGE.match(window, after.start())
            if rng:
                hits.append((_GRADE_TOKENS.get(rng.group(2).lower(), ""),
                             h.end() + rng.start(2), h.end() + rng.end(2), k))
        # "high grade", "low histological grade": the adjective precedes the
        # header, so the window before it has to be read as well.
        b0 = max(0, h.start() - 30)
        before = list(_GRADE_ADJECTIVE.finditer(text[b0:h.start()]))
        if before:
            last = before[-1]
            hits.append((_GRADE_TOKENS.get(last.group(1).lower(), ""), b0 + last.start(), h.end(),
                         "descriptive" if k != "prelim" else "prelim"))

    for m in _GRADE_SHORT.finditer(text):
        if _SPECIMEN_LABEL.search(text[max(0, m.start() - 25):m.start()]) or \
                _SPECIMEN_FOLLOW.search(text[m.end():m.end() + 40]):
            continue
        hits.append(("G" + m.group("value").upper(), m.start(), m.end(), kind_of(m.start())))
    for m in _GRADE_DIFF.finditer(text):
        if _OTHER_SCALE.search(text[max(0, m.start() - 30):m.end() + 30]):
            continue
        k = "prelim" if kind_of(m.start()) == "prelim" else "descriptive"
        hits.append((_GRADE_TOKENS[m.group("value").lower()], m.start(), m.end(), k))
        if m.group("second"):
            hits.append((_GRADE_TOKENS[m.group("second").lower()], m.start(), m.end(), k))
    for m in _ES_DIFFERENTIATION.finditer(text):
        hits.append((_GRADE_TOKENS.get(m.group(1).lower(), ""), m.start(1), m.end(1), "primary"))

    hits = [h for h in hits if h[0]]
    # Precedence 1: preliminary reads give way to any final value.
    if any(h[3] != "prelim" for h in hits):
        hits = [h for h in hits if h[3] != "prelim"]
    # Precedence 2: nuclear grade gives way to a FIGO/histologic/WHO grade.
    if any(h[3] == "primary" for h in hits):
        hits = [h for h in hits if h[3] != "nuclear"]
    # Precedence 3: a descriptive phrase immediately followed by an explicit
    # numeric grade ("Well differentiated astrocytoma (grade II)") is one
    # assertion, made in the numeric scale.
    numeric = [h for h in hits if h[3] in ("primary", "plain", "nuclear") and h[0].startswith("G")]
    hits = [h for h in hits
            if not (h[3] == "descriptive"
                    and any(0 <= n[1] - h[2] <= 80 for n in numeric))]
    return [(v, s, e) for v, s, e, _ in hits]


_STAGE_STATED = re.compile(
    r"\bstage\s*[:=]?\s*(?P<value>0|IV|I{1,3}|IS)\s*(?P<sub>[ABC1-3]\b)?",
    re.IGNORECASE,
)


def stated_stage(text: str) -> list[str]:
    out = []
    for m in _STAGE_STATED.finditer(text):
        sub = (m.group("sub") or "").strip().upper()
        out.append(f"Stage {m.group('value').upper()}{sub}")
    return out


# --------------------------------------------------------------------------
# Prostate grade group (ISUP 2014 / WHO 2016). Written from the grading
# convention before any model was run on the prostate dataset; see
# docs/PRAD-PREREGISTRATION.md.
# --------------------------------------------------------------------------

_GG_EXPLICIT = re.compile(
    r"\b(?:(?:ISUP|WHO)\s*)?(?:grade|grading|graduation)\s*group\s*(?:\(ISUP\)\s*)?[:=]?\s*(?P<v>[1-5])\b"
    r"|\bGG\s*(?P<v2>[1-5])\b"
    r"|\bISUP\s*(?:grade\s*)?[:=]?\s*(?P<v3>[1-5])\b",
    re.IGNORECASE)
# "Gleason score: 4 + 3 = 7b". The keyword must be on the same line, so the
# rows of a reference table ("3 + 4 7a 2") are not read as assertions.
_GLEASON_SUM = re.compile(r"gleason[^\n]{0,40}?\b(?P<a>[1-5])\s*\+\s*(?P<b>[1-5])\b", re.IGNORECASE)
# German convention: 7a = 3+4, 7b = 4+3.
_GLEASON_7AB = re.compile(r"gleason[^\n]{0,40}?\b7\s*(?P<ab>[ab])\b", re.IGNORECASE)
# A reference table row marked as the one that applies: "4 + 3 7b 3 x".
# The pre-registered version matched an upper-case X only; 333 of 340 reports
# mark the row with a lower-case x (found after the model runs, see
# docs/PRAD-PREREGISTRATION.md, "Deviations"). _GG_TABLE_ROW_PREREG keeps the
# original so the pre-registered analysis can still be reproduced.
_GG_TABLE_ROW_PREREG = re.compile(r"(?P<a>[3-5])\s*\+\s*(?P<b>[3-5])[^\n]{0,30}?\s(?P<g>[1-5])\s+X\b")
_GG_TABLE_ROW = re.compile(r"(?P<a>[3-5])\s*\+\s*(?P<b>[3-5])[^\n]{0,30}?\s(?P<g>[1-5])\s+[xX]\b")


def _gleason_to_group(a: int, b: int) -> str:
    s = a + b
    if s <= 6:
        return "1"
    if s == 7:
        return "2" if a == 3 else "3"
    return "4" if s == 8 else "5"


def stated_grade_group(text: str) -> list[str]:
    out: list[str] = []
    for m in _GG_EXPLICIT.finditer(text):
        out.append(m.group("v") or m.group("v2") or m.group("v3"))
    for m in _GG_TABLE_ROW.finditer(text):
        out.append(m.group("g"))
    for m in _GLEASON_SUM.finditer(text):
        out.append(_gleason_to_group(int(m.group("a")), int(m.group("b"))))
    for m in _GLEASON_7AB.finditer(text):
        out.append("2" if m.group("ab").lower() == "a" else "3")
    return out


def stated_values(text: str, field: str) -> list[str] | None:
    """Distinct values of `field` the report asserts. None where no reliable
    extractor exists, which is the honest answer for histology: diagnoses are
    free prose, and an extractor good enough to decide label support there
    would be the research problem itself, not a tool for auditing it."""
    if field in ("t", "n", "m"):
        vals = stated_tnm(text, field)
    elif field == "grade":
        vals = stated_grade(text)
    elif field == "stage":
        vals = stated_stage(text)
    elif field == "grade_group":
        vals = stated_grade_group(text)
    else:
        return None
    seen: list[str] = []
    for v in vals:
        if v not in seen:
            seen.append(v)
    return seen


# Grade equivalence for the *support* test only, never for scoring the model.
# A two-tier report ("high grade") and a three-tier registry code (G3) are
# treated as the same assertion here. That mapping is a clinical judgement and
# is deliberately not imported into `scoring`, where it would change what
# counts as a correct answer. Here it only makes "the label is unsupported"
# harder to claim, which is the safe direction for this audit.
_GRADE_TIERS = {
    "LOW": {"G1", "G2"},
    "HIGH": {"G3", "G4"},
    "INTERMEDIATE": {"G2", "G3"},
}


def _gold_grade_token(gold: object) -> str:
    """'G3' -> 'G3'; 'High Grade' -> 'HIGH'; 'Grade 2' -> 'G2'."""
    g = scoring.normalize_grade(gold)
    if re.fullmatch(r"g[1-4x]", g):
        return g.upper()
    word = g.replace("grade", "").strip()
    return _GRADE_TOKENS.get(word, word.upper())


def distinct_assertions(vals: list[str], field: str) -> int:
    """How many genuinely *competing* values the report states.

    Not the same as the number of tokens found. A report that says "WHO grade
    III" in the diagnosis and "high-grade glioma" in the frozen-section note
    has made one assertion twice, in two vocabularies -- counting it as two
    would label the case ambiguous when it is not. Only grade has two
    vocabularies, so only grade needs collapsing.
    """
    if field in ("t", "n", "m"):
        # "T4 ... T4a" or "pT2 ... pT2a" is one assertion at two levels of
        # detail, not two competing values: keep only the most specific.
        norm = {scoring.normalize_tnm(v) for v in vals}
        return len({v for v in norm if not any(w != v and w.startswith(v) for w in norm)})
    if field != "grade":
        return len({scoring.normalize(v) for v in vals})
    numeric = {v for v in vals if v.startswith("G")}
    descriptive = {v for v in vals if v in _GRADE_TIERS}
    # A descriptive token is redundant if some numeric token falls in its tier.
    unaccounted = {d for d in descriptive
                   if not (numeric & _GRADE_TIERS[d])}
    return len(numeric) + len(unaccounted)


def grade_supports(stated: str, gold: object) -> bool:
    g = _gold_grade_token(gold)
    if not g or stated == g:
        return bool(g) and stated == g
    if stated in _GRADE_TIERS and g in _GRADE_TIERS[stated]:
        return True
    # The reverse direction: registry says "High Grade", report says "G3".
    return g in _GRADE_TIERS and stated in _GRADE_TIERS[g]


# --------------------------------------------------------------------------
# Histology: a weaker, liberal containment test
# --------------------------------------------------------------------------

def histology_terms_present(text: str, value: str) -> bool:
    """Do the content words of a diagnosis appear in the report at all?

    Not an extractor and not a claim about what the report asserts -- the words
    may sit in a clinical history, a differential, or a negation. It answers
    only "could the model have read this from the text", which is enough to
    make a *liberal* support test: if the words are absent the diagnosis is
    certainly not stated. Uses the same 0.6 word-overlap threshold as
    `scoring.histology_match`, so support and correctness are judged on one
    standard.
    """
    gw = scoring._hist_words(value)
    if not gw:
        return False
    rw = scoring._hist_words(text)
    return len(gw & rw) / len(gw) >= 0.6


def shares_term(a: object, b: object) -> bool:
    """Do two diagnoses share a content word?

    The mechanical half of the vocabulary question. "Serous adenocarcinoma"
    and "Serous cystadenocarcinoma, NOS" share "serous"; "Acinar cell
    carcinoma" and "Squamous cell carcinoma" share "cell" and "carcinoma",
    which is why this is evidence and not a verdict. Whether a shared term
    means the same entity is an ICD-O-3 question for the oncology advisor
    (Q2, D11). Flagging the candidates mechanically is what keeps that review
    down to a reviewable list.
    """
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    aw, bw = scoring._hist_words(a), scoring._hist_words(b)
    return bool(aw and bw and (aw & bw))


def value_supported(text: str, value: object, field: str) -> bool | None:
    """Is `value` stated in the report? None where undecidable."""
    if not isinstance(value, str) or not value.strip():
        return None
    if field == "histology":
        return histology_terms_present(text, value)
    vals = stated_values(text, field)
    if vals is None:
        return None
    if field == "grade":
        return any(grade_supports(v, value) for v in vals)
    if field in ("t", "n", "m"):
        # A more specific statement supports a less specific registry value:
        # report "pT1c" supports registry "T1". Not the reverse: a report saying
        # only "pT1" does not establish registry "T1a".
        g = scoring.normalize_tnm(value)
        return any(scoring.match(v, value, field) or
                   (g and scoring.normalize_tnm(v).startswith(g)) for v in vals)
    return any(scoring.match(v, value, field) for v in vals)


def quotes_a_value(evidence: object, field: str) -> bool:
    """Does the quoted evidence contain a stated value of this field at all?

    The denominator for the extractor's recall check. Where the model quotes a
    tumour size or an invasion finding and names no category, it *derived* the
    answer by applying a staging rule rather than reading it off, and the
    extractor finding nothing is correct rather than a miss. Counting those as
    extractor failures understates its recall and hides a real behaviour.
    """
    if not isinstance(evidence, str) or not evidence.strip():
        return False
    if field == "histology":
        return True  # prose diagnosis; the containment test always applies
    vals = stated_values(evidence, field)
    return bool(vals)


# --------------------------------------------------------------------------
# Layer 1 classification
# --------------------------------------------------------------------------

#: Mechanical classes. Every error gets exactly one, by string matching only.
#
# An earlier version had a single `label_unsupported` class for every case
# where the registry's value was absent from the report. Inspecting those cases
# showed it was hiding three unrelated situations behind one number:
#
#   T          the category is almost never written. The model derives it from
#              an invasion depth or an extent description and gets the rule
#              slightly wrong. This is clinical inference, not extraction.
#   histology  the report states the diagnosis in clinical prose and the
#              registry codes it in ICD-O-3 ("serous adenocarcinoma" against
#              "Serous cystadenocarcinoma, NOS"). A vocabulary gap, which is
#              Q2/D11, not a disagreement about the patient.
#   grade      the model abstains and is right to: nothing is written.
#
# Those call for three different responses, so they get three classes. The
# division is still mechanical: it turns on whether the *model's* value is
# stated, and on whether the quoted evidence contains any category token.
CLASSES = (
    "fabricated_evidence",       # the quote is not in the report
    "abstained_label_absent",    # model said "not stated"; it really is not
    "registry_contradicts_text", # report states the model's value, not the registry's
    "derived_from_prose",        # no category written; the model inferred one
    "both_unsupported",          # neither value is in the report
    "ambiguous_multiple",        # report states several competing values
    "model_missed",              # value is in the report, model abstained
    "model_wrong",               # value is in the report, model asserted another
    "undecidable",               # no reliable support test for this field
)

#: Classes where the registry label, not the model, is the thing out of step
#: with the report. Grouped here so the share is computed in one place rather
#: than being re-derived at each call site.
NOT_MODEL_FAULT = ("abstained_label_absent", "registry_contradicts_text",
                   "ambiguous_multiple")

ABSTENTION = "not stated"
SPAN_THRESHOLD = 0.85


@dataclass(frozen=True)
class ErrorAudit:
    barcode: str
    field: str
    condition: str
    model: str
    gold: str
    predicted: str
    evidence: str
    mechanical_class: str
    gold_stated: bool | None
    pred_stated: bool | None
    n_stated_values: int | None
    stated_values: str
    abstained: bool
    # Mechanical evidence that a histology disagreement is an ICD-O-3
    # vocabulary gap rather than a disagreement about the patient.
    shares_term_with_gold: bool
    evidence_located: bool
    span_score: float
    ocr_cer: float | None
    # Carried through so the human validator sees what the checkers thought,
    # and so agreement can be computed against checker scores later.
    nli_general: float | None
    nli_medical: float | None
    judge_score: float | None
    judge_verdict: str | None

    def as_row(self) -> dict:
        return asdict(self)


def classify(record: dict, text: str,
             span_threshold: float = SPAN_THRESHOLD) -> ErrorAudit:
    """Assign one mechanical class to one wrong extraction.

    Order matters. Fabricated evidence is checked first because a quote that is
    not in the report makes every downstream question moot: there is nothing to
    reason about. Label support is checked next because it decides whether the
    error is the model's at all.

    `span_threshold` is exposed because the share of errors called fabricated
    rests entirely on it, and the 0.85 default is uncalibrated (Q3). A reported
    number that moves with an arbitrary constant has to be shown not to.
    """
    field = record["field"]
    gold = record.get("gold") or ""
    pred = record.get("predicted") or ""
    abstained = bool(record.get("abstained")) or pred.strip().lower() == ABSTENTION
    span = record.get("span_score")
    span = float(span) if span is not None else 0.0
    located = span >= span_threshold

    vals = stated_values(text, field)
    gold_stated = value_supported(text, gold, field)
    pred_stated = None if abstained else value_supported(text, pred, field)

    if record.get("evidence") and not located:
        cls = "fabricated_evidence"
    elif gold_stated is None:
        cls = "undecidable"
    elif not gold_stated:
        # The registry's value is nowhere in the report. Which of the three
        # reasons applies turns on what the model did about it.
        if abstained:
            cls = "abstained_label_absent"
        elif pred_stated:
            cls = "registry_contradicts_text"
        elif not quotes_a_value(record.get("evidence"), field):
            cls = "derived_from_prose"
        else:
            cls = "both_unsupported"
    elif vals is not None and distinct_assertions(vals, field) > 1:
        cls = "ambiguous_multiple"
    elif abstained:
        cls = "model_missed"
    else:
        cls = "model_wrong"

    return ErrorAudit(
        barcode=record["barcode"],
        field=field,
        condition=record.get("condition", ""),
        model=record.get("model", ""),
        gold=gold,
        predicted=pred,
        evidence=record.get("evidence") or "",
        mechanical_class=cls,
        gold_stated=gold_stated,
        pred_stated=pred_stated,
        n_stated_values=None if vals is None else distinct_assertions(vals, field),
        stated_values="; ".join(vals) if vals else "",
        abstained=abstained,
        shares_term_with_gold=shares_term(pred, gold),
        evidence_located=located,
        span_score=span,
        ocr_cer=record.get("ocr_cer"),
        nli_general=record.get("nli_general"),
        nli_medical=record.get("nli_medical"),
        judge_score=record.get("judge_score"),
        judge_verdict=record.get("judge_verdict"),
    )
