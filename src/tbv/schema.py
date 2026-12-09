"""The extraction record, and the JSON schema that constrains decoding.

One extraction is one (report, field) pair. Per-field rather than all-fields-
per-call because each field has its own cohort, its own retrieval query and its
own checker score; bundling them would make a single bad field contaminate the
rest of the record.

`evidence` is the whole point of the project: the model must quote the span of
the report that justifies `value`, so a checker has something to verify. The
quote is returned as text rather than character offsets because local 7-9B
models produce offsets that are almost always wrong, whereas quoted text can be
located after the fact by fuzzy matching (which also tolerates OCR noise).
"""

from __future__ import annotations

from dataclasses import dataclass, field as _field

NOT_STATED = "not stated"


@dataclass(frozen=True)
class Field:
    name: str
    label_col: str
    question: str
    # Shown to the model so it answers in the right vocabulary. Kept short:
    # long option lists crowd out the report in an 8 GB context.
    guidance: str


FIELDS: dict[str, Field] = {
    "stage": Field(
        "stage", "stage",
        "What is the AJCC pathologic stage?",
        'Answer like "Stage IIA" or "Stage IV". Use only the overall stage, not T/N/M.',
    ),
    "t": Field(
        "t", "t",
        "What is the AJCC pathologic T category?",
        'Answer like "T2" or "T3a". Use "TX" if it cannot be assessed.',
    ),
    "n": Field(
        "n", "n",
        "What is the AJCC pathologic N category?",
        'Answer like "N0" or "N1b". Use "NX" if it cannot be assessed.',
    ),
    "m": Field(
        "m", "m",
        "What is the AJCC pathologic M category?",
        'Answer like "M0" or "M1". Use "MX" if it cannot be assessed.',
    ),
    "grade": Field(
        "grade", "grade",
        "What is the tumour grade?",
        'Answer like "G2". Use the grade the report states.',
    ),
    # Prostate dataset only (data.load_prad). Prostate grade is reported as an
    # ISUP/WHO grade group, not on the G1-G4 scale, so it is its own field with
    # its own scorer and extractor rather than a variant of "grade".
    "grade_group": Field(
        "grade_group", "grade_group",
        "What is the tumour grade?",
        'Answer with the ISUP (WHO) grade group, like "Grade Group 2". '
        'Use the grade group the report states.',
    ),
    "histology": Field(
        "histology", "primary_diagnosis",
        "What is the histologic type of the tumour?",
        'Answer with the diagnosis name, e.g. "Adenocarcinoma, NOS".',
    ),
}


def json_schema(require_evidence: bool = True) -> dict:
    """Schema passed to the model's structured-output mode.

    In the Direct condition evidence is not requested at all, so the model is
    not silently penalised for omitting a field the prompt never asked for.
    """
    props: dict[str, dict] = {
        "value": {
            "type": "string",
            "description": f'The extracted value, or "{NOT_STATED}" if absent.',
        }
    }
    required = ["value"]
    if require_evidence:
        props["evidence"] = {
            "type": "string",
            "description": "Verbatim quote from the report supporting the value. "
                           "Copy exactly; do not paraphrase.",
        }
        required.append("evidence")
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


@dataclass
class Extraction:
    barcode: str
    field: str
    condition: str
    model: str
    value: str | None
    evidence: str | None = None
    retrieved_chunk_ids: list[int] = _field(default_factory=list)
    latency_s: float | None = None
    raw: str | None = None

    @property
    def abstained(self) -> bool:
        return self.value is None or self.value.strip().lower() == NOT_STATED
