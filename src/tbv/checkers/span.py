"""Checker 1 of 4: does the quoted evidence actually appear in the report?

This is the cheapest checker and the only one that can catch a fabricated quote
outright. It answers a narrower question than the other three: not "does this
evidence support the answer" but "does this evidence exist at all". A model that
invents a plausible-sounding quote fails here and nowhere else.

Matching is fuzzy because the corpus is OCR output. Requiring exact substring
matches would flag correct quotes as fabricated wherever the model silently
tidied "Recelpt" to "Receipt" -- a normalisation, not a hallucination.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


@dataclass(frozen=True)
class SpanResult:
    score: float          # 0-1; the checker's confidence the quote is real
    exact: bool
    start: int | None     # offsets into the ORIGINAL report text
    end: int | None
    length: int

    @property
    def located(self) -> bool:
        return self.start is not None


def check(evidence: str | None, report: str, threshold: float = 0.85) -> SpanResult:
    """Locate `evidence` within `report`.

    An empty or missing quote scores 0: under the Cite condition the model was
    required to provide one, so absence is a failure rather than a neutral.
    """
    if not evidence or not evidence.strip():
        return SpanResult(0.0, False, None, None, 0)

    needle, hay = normalize(evidence), normalize(report)
    if not needle:
        return SpanResult(0.0, False, None, None, 0)

    pos = hay.find(needle)
    if pos != -1:
        return SpanResult(1.0, True, pos, pos + len(needle), len(needle))

    # partial_ratio_alignment slides the quote along the report and reports where
    # the best window sat, which gives both a score and usable offsets.
    al = fuzz.partial_ratio_alignment(needle, hay)
    if al is None:
        return SpanResult(0.0, False, None, None, len(needle))

    score = al.score / 100.0
    if score < threshold:
        return SpanResult(score, False, None, None, len(needle))
    return SpanResult(score, False, al.dest_start, al.dest_end, len(needle))


def character_error_rate(evidence: str, report: str, result: SpanResult) -> float | None:
    """Edit distance between the quote and the text it matched, per character.

    Feeds the ensemble as the OCR-noise feature: a quote that matched only after
    heavy correction is weaker evidence than one that matched verbatim.
    """
    if not result.located:
        return None
    matched = normalize(report)[result.start:result.end]
    needle = normalize(evidence)
    if not needle:
        return None
    return Levenshtein.distance(needle, matched) / len(needle)
