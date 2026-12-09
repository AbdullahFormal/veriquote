"""Held-out-institution splitting.

The generalisation claim this project makes is that verification transfers to
hospitals it was not tuned on. That only holds if no institution appears on both
sides of a split, so every split groups on the TCGA Tissue Source Site code.

A plain random split would leak: reports from one hospital share templates,
dictation habits and OCR artefacts, so a model can recognise the institution
rather than read the pathology.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRAIN, VAL, TEST = "train", "val", "test"


def institution_split(
    df: pd.DataFrame,
    fracs: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 0,
) -> pd.Series:
    """Assign each row to train/val/test with no institution shared between them.

    Institutions are placed largest-first into whichever split is furthest below
    its target share. Greedy rather than random because site sizes are very
    uneven (686 sites, the largest ~170 reports, most under 10) and random
    assignment routinely misses a target by several points.
    """
    if not np.isclose(sum(fracs), 1.0):
        raise ValueError(f"fracs must sum to 1, got {sum(fracs)}")

    sizes = df.groupby("tss").size().sort_values(ascending=False)

    # Shuffle within equal sizes so the many tied small sites are not ordered
    # by site code, which correlates with cancer type.
    rng = np.random.default_rng(seed)
    sizes = (
        sizes.to_frame("n")
        .assign(jitter=rng.random(len(sizes)))
        .sort_values(["n", "jitter"], ascending=[False, True])
        .n
    )

    targets = dict(zip((TRAIN, VAL, TEST), (f * len(df) for f in fracs)))
    current = {TRAIN: 0.0, VAL: 0.0, TEST: 0.0}
    assignment: dict[str, str] = {}

    for site, n in sizes.items():
        pick = max(current, key=lambda s: targets[s] - current[s])
        assignment[site] = pick
        current[pick] += n

    return df.tss.map(assignment).rename("split")


def report(df: pd.DataFrame, split: pd.Series) -> pd.DataFrame:
    out = []
    for name in (TRAIN, VAL, TEST):
        sub = df[split == name]
        out.append({
            "split": name,
            "reports": len(sub),
            "share": len(sub) / len(df),
            "institutions": sub.tss.nunique(),
            "projects": sub.project_id.nunique(),
        })
    return pd.DataFrame(out)


def check_disjoint(df: pd.DataFrame, split: pd.Series) -> None:
    by_split = {s: set(df.tss[split == s]) for s in (TRAIN, VAL, TEST)}
    for a, b in ((TRAIN, VAL), (TRAIN, TEST), (VAL, TEST)):
        shared = by_split[a] & by_split[b]
        if shared:
            raise AssertionError(f"{a}/{b} share institutions: {sorted(shared)[:5]}")
