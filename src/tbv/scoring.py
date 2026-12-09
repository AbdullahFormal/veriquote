"""Scoring: is an extraction correct, and does a checker know when it isn't?

Two distinct questions live here, and conflating them is the mistake this
project exists to avoid.

RQ1/RQ2 ask whether the *extraction* is right, by comparing the prediction to
the GDC label.

RQ3/RQ4 ask whether a *checker* can tell. That is a detection problem, scored
against the known-correct labels rather than human judgement: the checker emits
a score, the ground truth is `not exact_match`, and a good checker gives low
scores to exactly the wrong extractions.

`errors_caught_at_fpr` is RQ4's headline metric. AUROC alone is not enough --
an operator has to pick a threshold, and what matters is how many wrong
extractions get flagged at a false-alarm rate a reviewer would actually accept.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np

_PUNCT = re.compile(r"[^a-z0-9]+")


def normalize(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return _PUNCT.sub(" ", value.lower()).strip()


def exact_match(pred: object, gold: object) -> bool:
    p, g = normalize(pred), normalize(gold)
    return bool(p) and p == g


# TNM categories carry a prefix declaring how the category was established:
# c clinical, p pathologic, y post-therapy, r recurrent, a autopsy. GDC stores
# the bare category ("T3") while pathologists write the prefixed form ("pT3").
# They denote the same category, so comparing the strings directly marks correct
# answers wrong -- which then hands RQ3 a set of "errors" that are nothing of
# the kind. See F12.
_TNM_PREFIX = re.compile(r"^[cpyra]+(?=[tnm])")
_STAGE_PREFIX = re.compile(r"^(?:ajcc\s+)?(?:pathologic\s+|clinical\s+)?stage\s+")

_GRADE_ALIASES = {
    "1": "g1", "i": "g1", "low": "g1", "well differentiated": "g1",
    "2": "g2", "ii": "g2", "intermediate": "g2", "moderately differentiated": "g2",
    "3": "g3", "iii": "g3", "high": "g3", "poorly differentiated": "g3",
    "4": "g4", "iv": "g4", "undifferentiated": "g4",
    "x": "gx", "gx": "gx", "cannot be assessed": "gx",
}


# Scorer version. 2 (default) extends the grade and TNM normalisers with surface
# forms the 100-case audit validation found being scored wrong although the
# model was right: "3/3", "2 (of 4)", "Fuhrman grade 2 of 4", "WHO grade II",
# OCR "Il" for II, "Moderate", "pT3N0", "T1b(m)", "T2,NOS". Version 1 is kept
# so the originally reported numbers stay reproducible (TBV_SCORER=1); the
# paper reports v1 against v2 as a sensitivity analysis.
SCORER_VERSION = int(os.environ.get("TBV_SCORER", "2"))


def normalize_tnm_v1(value: object) -> str:
    v = normalize(value).replace(" ", "")
    return _TNM_PREFIX.sub("", v)


_TNM_LEAD = re.compile(r"^[cpyra]*(t(?:is|[0-4x])[a-d]?\d?|n[0-3x][a-c]?|m[01x][a-c]?)")


def normalize_tnm(value: object) -> str:
    """The leading category only: 'pT3N0' -> 't3', 'T1b(m)' -> 't1b'."""
    if SCORER_VERSION == 1:
        return normalize_tnm_v1(value)
    v = normalize(value).replace(" ", "")
    m = _TNM_LEAD.match(v)
    return m.group(1) if m else normalize_tnm_v1(value)


def normalize_stage(value: object) -> str:
    v = normalize(value)
    v = _STAGE_PREFIX.sub("", v)
    return v.replace(" ", "")


def normalize_grade_v1(value: object) -> str:
    v = normalize(value)
    v = re.sub(r"^(?:histologic\s+|nuclear\s+|fuhrman\s+|tumou?r\s+)?grade\s*", "", v)
    v = v.replace(" ", "") if re.fullmatch(r"g?\s*[1-4x]", v.replace(" ", "")) else v
    return _GRADE_ALIASES.get(v, v)


# Two-tier 'high'/'low' stays its own category in v2: equating 'High Grade'
# with G3 is a clinical judgement (high grade spans G3-G4), not a surface form.
_GRADE_WORD = {"well": "g1", "moderate": "g2", "moderately": "g2", "intermediate": "g2",
               "poor": "g3", "poorly": "g3", "high": "high", "low": "low",
               "undifferentiated": "g4", "unknown": "gx", "x": "gx",
               "i": "g1", "ii": "g2", "iii": "g3", "iv": "g4"}


def normalize_grade(value: object) -> str:
    if SCORER_VERSION == 1:
        return normalize_grade_v1(value)
    raw = value if isinstance(value, str) else ""
    v = normalize(value)
    if not v:
        return ""
    v = re.sub(r"\bl\b|\bll\b", lambda m: "i" * len(m.group()), v)    # OCR l -> I
    v = re.sub(r"\bil\b|\bli\b", "ii", v)
    v = re.sub(r"\b(?:fuhrman|nuclear|histologic|tumou?r|figo|who|edmondson|steiner)\b", " ", v)
    v = re.sub(r"\b(?:out )?of [234]\b", " ", v)                        # '2 of 4'
    if re.search(r"[1-4]\s*/\s*[34]\b", raw):                           # '3/3' -> '3', not ranges
        v = re.sub(r"\b([1-4]) [34]\b", r"\1", v)
    v = re.sub(r"\b(?:grade|differentiated|differentiation|g)\b", " ", v)
    v = re.sub(r"\bunknown\b.*", "x", v)
    toks = v.split()
    if len(toks) == 1:
        t = toks[0]
        if re.fullmatch(r"g?[1-4x]", t):
            return "g" + t[-1]
        if t in _GRADE_WORD:
            return _GRADE_WORD[t]
    return normalize_grade_v1(value)


def tnm_match(pred: object, gold: object) -> bool:
    p, g = normalize_tnm(pred), normalize_tnm(gold)
    return bool(p) and p == g


def stage_match(pred: object, gold: object) -> bool:
    p, g = normalize_stage(pred), normalize_stage(gold)
    return bool(p) and p == g


def grade_match(pred: object, gold: object) -> bool:
    p, g = normalize_grade(pred), normalize_grade(gold)
    return bool(p) and p == g


_GG = re.compile(r"\b(?:who\s+|isup\s+)?(?:grade\s+group|grading\s+group|graduation\s+group|gg|isup(?:\s+grade)?)\s*([1-5])\b")


def normalize_grade_group(value: object) -> str:
    """ISUP grade group: 'Grade Group 2', 'GG2', 'ISUP 2', '2' -> '2'.

    A Gleason score is not converted: the field asks for the grade group, and
    scoring a Gleason answer as its group would credit an answer to a different
    question."""
    v = normalize(value)
    if not v:
        return ""
    if v in ("not stated", "not mentioned"):
        return "not stated"
    m = _GG.search(v)
    if m:
        return m.group(1)
    return v if re.fullmatch(r"[1-5]", v) else v


def grade_group_match(pred: object, gold: object) -> bool:
    p, g = normalize_grade_group(pred), normalize_grade_group(gold)
    return bool(p) and p == g


def match(pred: object, gold: object, field: str) -> bool:
    """Field-aware correctness. Every field needs its own normalisation: the
    label vocabulary and the report vocabulary differ in a different way for
    each one, and naive string equality corrupts the ground truth."""
    return {
        "t": tnm_match, "n": tnm_match, "m": tnm_match,
        "stage": stage_match,
        "grade": grade_match,
        "grade_group": grade_group_match,
        "histology": histology_match,
    }.get(field, exact_match)(pred, gold)


def coarse_match(pred: object, gold_coarse: object, coarsen) -> bool:
    """Credit 'T2a' against a gold of 'T2'. Substage precision is a separate,
    harder question and is reported separately."""
    if not isinstance(pred, str) or not isinstance(gold_coarse, str):
        return False
    c = coarsen(pred)
    return bool(c) and normalize(c) == normalize(gold_coarse)


# ICD-O-3 and clinical prose name the same entity differently. These are
# morphological variants of one term, not clinical judgements: a pathologist
# writing "invasive ductal carcinoma" and a registry coding "Infiltrating duct
# carcinoma, NOS" mean the same diagnosis.
#
# Deliberately excluded: pairs that are near-synonyms but clinically distinct,
# such as "serous carcinoma" vs "serous cystadenocarcinoma". Collapsing those is
# a clinical call, and it belongs to the oncology advisor (Q2), not to this
# table.
_SYNONYMS = {
    "infiltrating": "invasive",
    "duct": "ductal",
    "lobular": "lobular",
    "sqamous": "squamous",   # frequent OCR variant
    "carcinomas": "carcinoma",
    "adenocarcinomas": "adenocarcinoma",
}

_HIST_STOP = {"nos", "the", "of", "and", "type", "tumor", "tumour", "with", "features"}


def _hist_words(text: str) -> set[str]:
    return {
        _SYNONYMS.get(w, w)
        for w in normalize(text).split()
        if w not in _HIST_STOP
    }


def histology_match(pred: object, gold: object) -> bool:
    """Histology labels are ICD-O-3 controlled vocabulary ("Infiltrating duct
    carcinoma, NOS") while reports use clinical phrasing ("invasive ductal
    carcinoma"). Exact string equality would score a correct answer wrong.

    Deliberately lenient, and reported alongside the strict exact-match number
    so the gap between them is visible rather than hidden. See D11: the
    principled fix is to score against the ICD-O-3 morphology code instead of
    the label string, which sidesteps string matching entirely.
    """
    p, g = normalize(pred), normalize(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    pw, gw = _hist_words(p), _hist_words(g)
    if not pw or not gw:
        return False
    return len(pw & gw) / len(gw) >= 0.6


# --------------------------------------------------------------------------
# Detection metrics: can a checker flag the wrong extractions?
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Detection:
    auroc: float
    n: int
    n_errors: int
    # Share of wrong extractions flagged, at each tolerated false-alarm rate.
    recall_at_fpr: dict[float, float]
    threshold_at_fpr: dict[float, float]
    # What the false-alarm rate actually came out at. With tied scores an
    # operating point may not be reachable exactly, and a recall figure is
    # meaningless without knowing the FPR it was bought at.
    achieved_fpr: dict[float, float]


def auroc(scores: np.ndarray, is_error: np.ndarray) -> float:
    """Probability a randomly chosen error scores lower than a randomly chosen
    correct extraction. Computed via the rank identity, ties averaged."""
    scores, is_error = np.asarray(scores, float), np.asarray(is_error, bool)
    pos, neg = (~is_error).sum(), is_error.sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = scores.argsort()
    ranks = np.empty(len(scores), float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # Average ranks within tied score groups so a constant checker scores 0.5.
    for value in np.unique(scores):
        m = scores == value
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[~is_error].sum() - pos * (pos + 1) / 2) / (pos * neg))


def errors_caught_at_fpr(
    scores: np.ndarray,
    is_error: np.ndarray,
    fprs: tuple[float, ...] = (0.05, 0.10, 0.20),
) -> Detection:
    """Flag an extraction when its checker score falls below a threshold.

    The threshold is chosen on the *correct* extractions so that no more than
    `fpr` of them are flagged, then recall is measured on the errors. This is
    the operating point a reviewer cares about: "if I accept re-reading 10% of
    good answers, what share of bad ones do I catch?"

    Thresholds are selected from the observed scores rather than by quantile.
    A quantile lands *on* a tied value, and `score <= threshold` then sweeps up
    every extraction sharing it -- so a checker emitting four distinct values
    (the LLM judge) or almost all 1.0 (span matching) reports a recall of 1.000
    at a false-alarm rate far above the nominal one. Here the largest threshold
    whose achieved FPR stays within budget is chosen instead, and when no
    threshold qualifies the honest answer is that nothing can be flagged at
    that operating point.
    """
    scores, is_error = np.asarray(scores, float), np.asarray(is_error, bool)
    ok = ~is_error
    recall, thresh, achieved = {}, {}, {}

    if ok.sum() == 0 or is_error.sum() == 0:
        nan = {f: float("nan") for f in fprs}
        return Detection(auroc(scores, is_error), len(scores), int(is_error.sum()),
                         nan, dict(nan), dict(nan))

    ok_scores = scores[ok]
    err_scores = scores[is_error]
    candidates = np.unique(scores)
    # FPR is monotone in the threshold, so this is the achieved rate for each.
    candidate_fpr = np.array([(ok_scores <= t).mean() for t in candidates])

    for fpr in fprs:
        usable = candidates[candidate_fpr <= fpr]
        if usable.size == 0:
            # Even the lowest score flags too many correct extractions.
            recall[fpr], thresh[fpr], achieved[fpr] = 0.0, float("-inf"), 0.0
            continue
        t = float(usable.max())
        thresh[fpr] = t
        recall[fpr] = float((err_scores <= t).mean())
        achieved[fpr] = float((ok_scores <= t).mean())

    return Detection(
        auroc=auroc(scores, is_error),
        n=len(scores),
        n_errors=int(is_error.sum()),
        recall_at_fpr=recall,
        threshold_at_fpr=thresh,
        achieved_fpr=achieved,
    )


def bootstrap_ci(
    values: np.ndarray,
    statistic=np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate with a percentile bootstrap interval, as the proposal's
    evaluation plan requires on every headline number."""
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boots = np.array([statistic(values[i]) for i in idx])
    return (
        float(statistic(values)),
        float(np.quantile(boots, alpha / 2)),
        float(np.quantile(boots, 1 - alpha / 2)),
    )


def macro_f1(pred: list, gold: list) -> float:
    """Unweighted mean F1 across classes, so a long tail of rare cancer types
    is not drowned out by adenocarcinoma."""
    classes = {normalize(g) for g in gold if normalize(g)}
    f1s = []
    for c in classes:
        tp = sum(normalize(p) == c and normalize(g) == c for p, g in zip(pred, gold))
        fp = sum(normalize(p) == c and normalize(g) != c for p, g in zip(pred, gold))
        fn = sum(normalize(p) != c and normalize(g) == c for p, g in zip(pred, gold))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1s)) if f1s else float("nan")
