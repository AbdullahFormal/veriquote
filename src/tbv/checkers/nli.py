"""Checkers 2 and 3 of 4: does the evidence entail the extracted value?

The span checker (checker 1) only asks whether the quote exists. These ask the
harder question: granting that the quote is real, does it actually support the
answer? A model that quotes a genuine passage about the wrong specimen passes
checker 1 and should fail here.

The claim-evidence pair is cast as natural language inference:

    premise    the quoted evidence
    hypothesis a sentence asserting the extracted value

and the checker's score is P(entailment). Casting it this way is what lets a
general-domain NLI model be compared directly against a clinically tuned one,
which is the RQ3 comparison.

Both models are small enough (~400-700 MB) to sit alongside a 7-9B extraction
model in 8 GB, so no unloading dance is needed.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from dataclasses import dataclass

GENERAL_NLI = "microsoft/deberta-large-mnli"

# The clinical checker is the general one fine-tuned on MedNLI, trained by
# scripts/train_mednli.py and kept local because it derives from credentialed
# data. Starting from the same base is deliberate: it holds architecture,
# pretraining and label space fixed so RQ3's comparison isolates clinical
# adaptation rather than picking up whatever else another checkpoint differs by.
_LOCAL_MEDNLI = Path(__file__).resolve().parents[3] / "models" / "deberta-large-mednli"
MEDICAL_NLI = str(_LOCAL_MEDNLI) if (_LOCAL_MEDNLI / "config.json").exists() else GENERAL_NLI

# True while the clinical model is absent and both columns are the same
# checkpoint. Runs made in that state are recorded as placeholders so they can
# never be mistaken for the real comparison.
MEDICAL_IS_PLACEHOLDER = MEDICAL_NLI == GENERAL_NLI

# Hypothesis templates. Phrased as a pathologist would write the finding, so the
# entailment model is not penalised for register mismatch against report text.
TEMPLATES: dict[str, str] = {
    "t": "The pathologic T category is {value}.",
    "n": "The pathologic N category is {value}.",
    "m": "The pathologic M category is {value}.",
    "stage": "The pathologic stage is {value}.",
    "grade": "The tumour grade is {value}.",
    "grade_group": "The tumour grade is {value}.",
    "histology": "The histologic type is {value}.",
}


def hypothesis(field: str, value: str) -> str:
    return TEMPLATES[field].format(value=value)


@dataclass(frozen=True)
class NLIResult:
    entailment: float
    neutral: float
    contradiction: float

    @property
    def score(self) -> float:
        """The checker's output: confidence the evidence supports the value."""
        return self.entailment


def release() -> None:
    """Evict NLI models from the GPU.

    Non-negotiable before the judge runs. PyTorch holds ~2.3 GB for DeBERTa and
    does not give it back on its own, while Ollama needs 6.2 GB for an 8B model
    plus a KV cache per concurrent request. On an 8 GB card the two do not fit,
    and the failure is ugly: Ollama cannot allocate, llama-server dies during
    startup, and the errors that surface afterwards (device busy, buffer
    overrun, failed model load) all point away from the real cause.
    """
    _pipe.cache_clear()

    # Only touch torch if it is already loaded. Importing it here would defeat
    # the point: --judge-only exists so the judge runs in a process that never
    # brings torch in, and a bare `import torch` pulls in CUDA DLLs worth
    # hundreds of megabytes of address space -- enough, on a machine already
    # under memory pressure, to fail with "the paging file is too small".
    if "torch" not in sys.modules:
        return

    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@functools.lru_cache(maxsize=2)
def _pipe(model_name: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    return tok, model, device


def fingerprint(model_name: str) -> dict:
    _, model, device = _pipe(model_name)
    return {
        "nli_model": model_name,
        "labels": model.config.id2label,
        "device": device,
    }


def _label_index(model, want: str) -> int:
    for i, name in model.config.id2label.items():
        if name.lower().startswith(want):
            return int(i)
    raise KeyError(f"no {want!r} label in {model.config.id2label}")


def check_batch(
    pairs: list[tuple[str, str]],
    model_name: str = GENERAL_NLI,
    batch_size: int = 16,
) -> list[NLIResult]:
    """Score (premise, hypothesis) pairs. Batched because per-pair calls waste
    most of the GPU on a run of thousands."""
    import torch

    tok, model, device = _pipe(model_name)
    ent = _label_index(model, "entail")
    con = _label_index(model, "contradict")
    neu = _label_index(model, "neutral")

    out: list[NLIResult] = []
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        enc = tok(
            [p for p, _ in batch], [h for _, h in batch],
            return_tensors="pt", padding=True, truncation=True, max_length=512,
        ).to(device)
        with torch.no_grad():
            probs = model(**enc).logits.softmax(-1).cpu()
        out.extend(
            NLIResult(float(r[ent]), float(r[neu]), float(r[con])) for r in probs
        )
    return out


def check(evidence: str, field: str, value: str, model_name: str = GENERAL_NLI) -> NLIResult:
    if not evidence or not value:
        return NLIResult(0.0, 0.0, 0.0)
    return check_batch([(evidence, hypothesis(field, value))], model_name)[0]
