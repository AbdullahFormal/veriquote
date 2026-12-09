"""Within-report evidence retrieval (the RQ2 comparison).

Retrieval runs inside a single report, not across the corpus: the task is to
find which part of this report answers the question, so every report gets its
own small index.

Note this is not about fitting the context window. Only 8% of reports exceed
~2,000 tokens and 0.4% exceed ~4,000, so almost every report fits whole into a
7-9B model. Retrieval is therefore testing whether *focusing* the model helps
even when truncation is unnecessary, which isolates distraction effects from
context-limit effects.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from .chunking import Chunk, chunk_text

# Kept with the retriever rather than the output schema: these are search terms,
# chosen to match report vocabulary, not instructions to the model.
FIELD_QUERIES: dict[str, str] = {
    "stage": "ajcc pathologic stage staging pt pn pm tnm summary",
    "t": "pathologic t primary tumor pt tumor size extent invasion",
    "n": "pathologic n regional lymph nodes pn nodal metastasis involved",
    "m": "pathologic m distant metastasis pm metastatic",
    "grade": "histologic grade nuclear grade fuhrman gleason differentiation g1 g2 g3",
    "grade_group": "gleason score pattern isup who grade group grading",
    "histology": "histologic type diagnosis carcinoma adenocarcinoma tumor type morphology",
}

# Keeps alphanumeric medical tokens intact: pT1, G2, N0 must not be split.
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int


class BM25Report:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(chunk_text(c)) for c in chunks]) if chunks else None

    def search(self, query: str, k: int = 3) -> list[Hit]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [Hit(self.chunks[i], float(scores[i]), r) for r, i in enumerate(order)]

    def for_field(self, field: str, k: int = 3) -> list[Hit]:
        return self.search(FIELD_QUERIES[field], k)


def assemble(hits: list[Hit]) -> str:
    """Retrieved context, restored to document order so the model reads sections
    in the sequence the pathologist wrote them rather than by relevance."""
    return "\n\n".join(chunk_text(h.chunk) for h in sorted(hits, key=lambda h: h.chunk.index))
