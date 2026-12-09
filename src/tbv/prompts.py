"""Prompt construction for the three extraction conditions (RQ2).

The conditions differ in exactly one respect each, so any accuracy difference is
attributable:

    DIRECT            whole report, answer only
    CITE              whole report, answer + quoted evidence
    RETRIEVE_CITE     top-k retrieved chunks, answer + quoted evidence

CITE minus DIRECT isolates the cost of demanding evidence. RETRIEVE_CITE minus
CITE isolates the effect of narrowing the context. The instruction text is
otherwise identical across conditions, and the report is placed last so the
question stays in view.
"""

from __future__ import annotations

from .schema import FIELDS, NOT_STATED

DIRECT = "direct"
CITE = "cite"
RETRIEVE_CITE = "retrieve_cite"
CONDITIONS = (DIRECT, CITE, RETRIEVE_CITE)

SYSTEM = (
    "You are reading a pathology report and extracting a single structured "
    "field. Answer only from the report. Do not infer, estimate, or use outside "
    "medical knowledge to fill gaps."
)

_EVIDENCE_RULE = (
    'Quote the evidence exactly as it appears in the report, copied character '
    'for character. Do not paraphrase, correct spelling, or expand '
    'abbreviations. If the report does not state the answer, set value to '
    f'"{NOT_STATED}" and quote the passage that comes closest.'
)

_NO_EVIDENCE_RULE = (
    f'If the report does not state the answer, set value to "{NOT_STATED}".'
)


def build(field: str, report_text: str, condition: str) -> tuple[str, str]:
    """Return (system, user) messages."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    f = FIELDS[field]
    rule = _NO_EVIDENCE_RULE if condition == DIRECT else _EVIDENCE_RULE
    label = "REPORT" if condition != RETRIEVE_CITE else "REPORT EXCERPTS"

    user = (
        f"{f.question}\n"
        f"{f.guidance}\n"
        f"{rule}\n\n"
        f"--- {label} ---\n"
        f"{report_text}\n"
        f"--- END ---"
    )
    return SYSTEM, user


def requires_evidence(condition: str) -> bool:
    return condition != DIRECT
