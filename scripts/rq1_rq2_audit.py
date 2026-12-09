"""Re-examine RQ1 and RQ2 in the light of F27.

    python scripts/rq1_rq2_audit.py

F27 established that 38.5% of wrong extractions are not the model's error: the
registry's value is nowhere in the report, or several competing values are, or
the model abstained and was right to. RQ1 and RQ2 were both measured before
that was known, and both use plain exact-match accuracy, which charges every
one of those cases to the model. Two specific consequences follow, and neither
has been propagated.

**RQ1 understates extraction ability, by a different amount per field.** The
denominator includes cases no reader could have got right. The informative
figure is accuracy on the subset where the report actually supports the label,
reported alongside the raw number rather than instead of it.

**RQ2 may be measuring abstention, not accuracy.** This is the serious one.
The cite conditions require the model to quote its evidence. A model that
cannot find a quote has an easy out: answer "not stated". If citing raises the
abstention rate, then citing looks worse on exact-match accuracy while
actually behaving *better* -- declining to answer when the report does not say.
F17's headline, that retrieval costs 5-8 points on T and grade, would then be
partly or wholly an artefact of appropriate abstention, and the conclusion
would be close to backwards.

That is a confound this study should find in its own results rather than have
pointed out, so it is tested directly: abstention rate by condition, and then
RQ2 recomputed three ways on the same records.

CPU only. No model is called.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tbv import audit, data, runlog, scoring  # noqa: E402

CONDITIONS = ("direct", "cite", "retrieve_cite")


def load_cells() -> pd.DataFrame:
    """One row per extraction, across all 18 cells, with report text joined."""
    df = data.load()
    text = dict(zip(df.barcode, df.text))

    frames = []
    for m in runlog.list_runs():
        c = m.get("config", {})
        if "checkers" in m["name"] or m.get("n_records") != 500:
            continue
        if not c.get("condition"):
            continue
        # The chunk-size ablation reuses the retrieve_cite cells at other chunk
        # sizes; only the a-priori 700-character setting belongs in RQ1/RQ2.
        if c.get("chunk_target", 700) != 700:
            continue
        # Only the 18 validation cells: later runs (test split, multi-diagnosis
        # cohort, hybrid retriever) have their own scripts and would be pooled.
        if (c.get("split", "val") != "val" or c.get("dataset", "tcga") != "tcga"
                or c.get("retriever", "bm25") != "bm25"):
            continue
        d = pd.DataFrame(runlog.load_records(m["run_id"]))
        if d.empty:
            continue
        d["text"] = d.barcode.map(text)
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    return out[out.text.notna()].reset_index(drop=True)


def annotate(df: pd.DataFrame) -> pd.DataFrame:
    """Add the two things F27 made computable."""
    df = df.copy()
    df["abstained_flag"] = (
        df.abstained.fillna(False).astype(bool)
        | df.predicted.fillna("").str.strip().str.lower().eq(audit.ABSTENTION)
    )
    # Is the registry's value stated in the report at all? The same liberal,
    # recall-oriented test as the error audit, validated there at 0.995-0.997.
    df["gold_stated"] = [
        audit.value_supported(t, g, f)
        for t, g, f in zip(df.text, df.gold, df.field)
    ]
    return df


def main() -> None:
    df = annotate(load_cells())
    print(f"{len(df)} extractions across {df.groupby(['model','field','condition']).ngroups} cells\n")
    pd.set_option("display.width", 220)

    # ------------------------------------------------------------------
    # The confound: does citing change how often the model declines?
    # ------------------------------------------------------------------
    print("=" * 72)
    print("abstention rate by condition. If citing raises this, RQ2 is partly")
    print("measuring abstention rather than accuracy.")
    print("=" * 72)
    ab = (df.groupby(["model", "field", "condition"]).abstained_flag.mean()
            .unstack("condition")[list(CONDITIONS)].round(3))
    print(ab.to_string())

    print("\nof those abstentions, the share where the label really is absent")
    print("(the model declining correctly):")
    sub = df[df.abstained_flag]
    right = (sub.assign(correct_to_abstain=~sub.gold_stated.fillna(True))
                .groupby(["model", "field", "condition"]).correct_to_abstain.mean()
                .unstack("condition").reindex(columns=list(CONDITIONS)).round(3))
    print(right.to_string())

    # ------------------------------------------------------------------
    # RQ2, three ways on the same records
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("RQ2 recomputed. 'raw' is what F17 reported. 'supported' restricts to")
    print("records whose label the report actually states. 'answered' drops")
    print("abstentions, so it asks: when the model commits, is it right?")
    print("=" * 72)

    rows = []
    for (model, field, cond), g in df.groupby(["model", "field", "condition"]):
        supported = g[g.gold_stated == True]  # noqa: E712
        answered = g[~g.abstained_flag]
        rows.append({
            "model": model, "field": field, "condition": cond,
            "n": len(g),
            "raw": round(g.exact_match.mean(), 3),
            "supported": round(supported.exact_match.mean(), 3) if len(supported) else None,
            "n_supported": len(supported),
            "answered": round(answered.exact_match.mean(), 3) if len(answered) else None,
            "abstain": round(g.abstained_flag.mean(), 3),
        })
    res = pd.DataFrame(rows)

    for metric in ("raw", "supported", "answered"):
        print(f"\n--- {metric} accuracy ---")
        t = (res.pivot_table(index=["model", "field"], columns="condition",
                             values=metric)
                .reindex(columns=list(CONDITIONS)).round(3))
        t["cite-direct"] = (t["cite"] - t["direct"]).round(3)
        t["retr-direct"] = (t["retrieve_cite"] - t["direct"]).round(3)
        print(t.to_string())

    print("\n" + "=" * 72)
    print("does the F17 conclusion survive? sign of the retrieval penalty under")
    print("each denominator, per cell:")
    print("=" * 72)
    verdict = []
    for (model, field), g in res.groupby(["model", "field"]):
        p = g.set_index("condition")
        row = {"model": model, "field": field}
        for metric in ("raw", "supported", "answered"):
            try:
                row[metric] = round(p.loc["retrieve_cite", metric]
                                    - p.loc["direct", metric], 3)
            except (KeyError, TypeError):
                row[metric] = None
        verdict.append(row)
    v = pd.DataFrame(verdict)
    print(v.to_string(index=False))

    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "rq1_rq2_audit.csv", index=False)
    ab.to_csv(out / "rq2_abstention.csv")
    print(f"\nwrote {out}/rq1_rq2_audit.csv and rq2_abstention.csv")


if __name__ == "__main__":
    main()
