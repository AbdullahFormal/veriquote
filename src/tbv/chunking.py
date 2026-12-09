"""Segment a report into retrievable chunks.

TCGA reports arrive as one unbroken string with no newlines, so there is no
layout to exploit. What survives is a label-colon structure ("Histologic type:",
"Gross Description:") which is present in 96% of reports at a median of 18
headers each, and which names the target fields almost directly.

Chunks carry character offsets because evidence spans are located back into the
original text later; losing offsets would make provenance unverifiable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# A header is a capitalised phrase ending in a colon, preceded by a sentence
# boundary. The lookbehind stops mid-sentence colons (e.g. "measuring: 2 cm")
# from being treated as section starts.
HEADER = re.compile(r"(?:^|(?<=[.;:)\]]\s)|(?<=[.;:)\]]))\s*([A-Z][A-Za-z0-9 /&'()\-]{2,45}):\s")

_SENTENCE = re.compile(r"(?<=[.;])\s+")


@dataclass(frozen=True)
class Chunk:
    index: int
    header: str | None
    text: str
    start: int
    end: int

    def __len__(self) -> int:
        return len(self.text)


def _raw_segments(text: str) -> list[tuple[str | None, int, int]]:
    marks = [(m.start(), m.end(), m.group(1).strip()) for m in HEADER.finditer(text)]
    if not marks:
        return [(None, 0, len(text))]

    segs: list[tuple[str | None, int, int]] = []
    if marks[0][0] > 0:
        segs.append((None, 0, marks[0][0]))
    for i, (s, e, label) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        segs.append((label, s, end))
    return segs


def _split_long(text: str, start: int, limit: int) -> list[tuple[int, int]]:
    """Break an oversized segment on sentence boundaries, falling back to a hard
    cut when a single 'sentence' exceeds the limit (OCR runs can be enormous)."""
    spans, cur = [], start
    for piece in _SENTENCE.split(text):
        if not piece:
            continue
        pos = text.find(piece, cur - start) + start
        end = pos + len(piece)
        if spans and end - spans[-1][0] > limit:
            spans.append((pos, end))
        elif spans:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((pos, end))
        cur = end
    out = []
    for s, e in spans:
        while e - s > limit:
            out.append((s, s + limit))
            s += limit
        out.append((s, e))
    return out


def split_report(text: str, target: int = 700, limit: int = 1400) -> list[Chunk]:
    """Segment into chunks of roughly `target` characters, never above `limit`.

    Adjacent short segments are packed together: a bare "Margins: Free of tumor."
    retrieves poorly on its own, but reads well beside its neighbours.
    """
    chunks: list[Chunk] = []
    buf_start: int | None = None
    buf_end = 0
    buf_header: str | None = None

    def flush() -> None:
        nonlocal buf_start, buf_end, buf_header
        if buf_start is None:
            return
        body = text[buf_start:buf_end].strip()
        if body:
            chunks.append(Chunk(len(chunks), buf_header, body, buf_start, buf_end))
        buf_start, buf_header = None, None

    for header, s, e in _raw_segments(text):
        if e - s > limit:
            flush()
            for ss, ee in _split_long(text[s:e], s, limit):
                body = text[ss:ee].strip()
                if body:
                    chunks.append(Chunk(len(chunks), header, body, ss, ee))
            continue

        if buf_start is None:
            buf_start, buf_end, buf_header = s, e, header
        elif e - buf_start <= target:
            buf_end = e
        else:
            flush()
            buf_start, buf_end, buf_header = s, e, header

    flush()
    return chunks


def chunk_text(chunk: Chunk) -> str:
    """Retrieval surface: the header is repeated into the body because field
    names ("Histologic grade") are often the strongest query match available."""
    return f"{chunk.header}: {chunk.text}" if chunk.header else chunk.text
