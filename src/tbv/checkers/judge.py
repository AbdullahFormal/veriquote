"""Checker 4 of 4: a second local model asked whether the quote supports the answer.

The most expensive checker by a wide margin, and the one the cost-aware ensemble
(RQ4) should learn to invoke sparingly. Its value is that it can reason about
the relationship between claim and evidence in ways a 512-token entailment
classifier cannot -- that "pT2" supports "T2", or that a measurement of a
*different* specimen does not support a claim about this one.

Two deliberate choices:

The judge never sees the extraction model's identity, nor the gold label. It
sees only the report excerpt, the claim, and the quote. Anything else invites it
to agree with a model it recognises rather than read the evidence.

It returns a graded verdict rather than yes/no, because a checker that only
emits two values cannot be swept across thresholds, and the whole of RQ3 and RQ4
depends on ranking extractions by confidence.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..backend import Ollama
from .nli import hypothesis

SYSTEM = (
    "You verify citations in pathology reports. You are given a claim and a "
    "quotation that is supposed to support it. Decide whether the quotation "
    "actually supports the claim. Judge only what the quotation says. Do not "
    "use outside medical knowledge, and do not guess whether the claim is "
    "true in general."
)

# The rubric is graded so the checker produces a ranking rather than a verdict.
# `partial` is the load-bearing level: it separates a quote about the right
# entity with insufficient detail from one about the wrong entity entirely.
VERDICTS = {
    "supports": 1.0,
    "partial": 0.5,
    "unrelated": 0.15,
    "contradicts": 0.0,
}

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "reason": {"type": "string", "description": "One short sentence."},
    },
    "required": ["verdict", "reason"],
    "additionalProperties": False,
}

_TEMPLATE = """Claim: {claim}

Quotation from the report:
"{evidence}"

Does the quotation support the claim?
- supports: the quotation states the claim directly.
- partial: the quotation concerns the right finding but does not fully establish the claim.
- unrelated: the quotation concerns something else.
- contradicts: the quotation states something incompatible with the claim.
"""


@dataclass(frozen=True)
class JudgeResult:
    verdict: str
    score: float
    reason: str
    latency_s: float

    @property
    def parsed(self) -> bool:
        return self.verdict in VERDICTS


def check(
    evidence: str | None,
    field: str,
    value: str | None,
    model: Ollama,
) -> JudgeResult:
    if not evidence or not value:
        return JudgeResult("unrelated", 0.0, "no evidence or no value", 0.0)

    user = _TEMPLATE.format(claim=hypothesis(field, value), evidence=evidence.strip())
    completion = model.generate(SYSTEM, user, SCHEMA)

    obj = completion.parsed or {}
    verdict = str(obj.get("verdict", "")).strip().lower()
    # An unparseable verdict scores at the midpoint rather than 0: a judge that
    # failed to answer is uninformative, and scoring it as a rejection would
    # make parse failures look like caught errors.
    score = VERDICTS.get(verdict, 0.5)
    return JudgeResult(
        verdict=verdict or "unparsed",
        score=score,
        reason=str(obj.get("reason", ""))[:300],
        latency_s=completion.latency_s,
    )
