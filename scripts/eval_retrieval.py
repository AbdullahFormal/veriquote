"""Label-free retrieval evaluation: does the top-k contain the answer?

Runs with no model at all. For each report we know the true stage from GDC, so
we can ask whether a mention of that stage survives retrieval. That gives a
recall ceiling for the Retrieve-then-cite condition: if the answer is not in the
retrieved context, no amount of model quality recovers it.

Used here to choose the chunk size before spending GPU hours.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbv import chunking, data, retrieval  # noqa: E402

ROMAN = {"0": "0", "I": "I", "II": "II", "III": "III", "IV": "IV"}


def stage_patterns(coarse: str) -> re.Pattern | None:
    """Ways a pathologist writes a stage: 'Stage III', 'pT3', bare roman."""
    if coarse not in ROMAN:
        return None
    r = ROMAN[coarse]
    return re.compile(rf"\bstage\s*{r}\b|\bp?T{{0,1}}\s*{r}\b", re.IGNORECASE)


def evaluate(df: pd.DataFrame, target: int, ks=(1, 2, 3), n: int = 600, seed: int = 0) -> dict:
    sample = df.dropna(subset=["stage_coarse"]).sample(min(n, len(df)), random_state=seed)
    present = 0
    hits = {k: 0 for k in ks}
    chunk_counts = []

    for _, row in sample.iterrows():
        pat = stage_patterns(row.stage_coarse)
        if pat is None or not pat.search(row.text):
            continue
        present += 1

        chunks = chunking.split_report(row.text, target=target, limit=target * 2)
        chunk_counts.append(len(chunks))
        index = retrieval.BM25Report(chunks)
        top = index.for_field("stage", k=max(ks))
        for k in ks:
            if any(pat.search(h.chunk.text) for h in top[:k]):
                hits[k] += 1

    return {
        "target_chars": target,
        "answer_in_report": present,
        "of_sampled": len(sample),
        "mean_chunks": round(sum(chunk_counts) / max(1, len(chunk_counts)), 1),
        **{f"recall@{k}": round(hits[k] / max(1, present), 3) for k in ks},
    }


def main() -> None:
    df = data.cohort(data.load(), "stage")
    rows = [evaluate(df, t) for t in (350, 500, 700, 1000, 1400)]
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    print(
        f"\nanswer string present in {rows[0]['answer_in_report']}/{rows[0]['of_sampled']} "
        f"sampled reports ({rows[0]['answer_in_report'] / rows[0]['of_sampled']:.0%})"
    )


if __name__ == "__main__":
    main()
