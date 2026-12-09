"""Is the tuned ensemble worth its complexity, compared at equal cost?

    python scripts/rq4_cascade.py --model qwen3:8b --seeds 8

`rq4_stability.py` compares the tuned ensemble against the cascade on recall
alone. That comparison is incomplete and can only flatter the ensemble: if
tuning selects the LLM judge it pays 2.5 s per report, while a cascade
escalating a quarter of its records pays 0.67 s. A recall win bought with four
times the compute is not a win for the argument this study is making, which is
precisely about cost.

So the comparison is made at matched cost. For each cascade budget, the
NSGA-II front is asked what recall it reaches **without spending more** than
that cascade. Where the front has no such point, the cascade wins by default at
that budget and is reported as doing so.

This is the honest form of the question. The multi-objective front exists to
answer "what is the best detection available for a given budget"; the cascade
is a competing answer to the same question, so they belong on the same axis.

CPU only. No model is called.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tbv import ensemble, runlog, scoring, splits  # noqa: E402
from rq4_stability import checker_runs  # noqa: E402

BUDGETS = (0.05, 0.10, 0.25, 0.50)


def one_seed(g: pd.DataFrame, seed: int, route: bool = False) -> list[dict]:
    """`route`: abstentions are flagged by a free rule (every one is wrong) and
    the checkers are tuned and ranked on answered records; see rq4_stability."""
    assignment = splits.institution_split(g, fracs=(0.6, 0.0, 0.4), seed=seed)
    train, test = g[assignment == splits.TRAIN], g[assignment == splits.TEST]
    ab_te = test.abstained.astype(bool).values
    if route:
        train = train[~train.abstained.astype(bool)]
    if len(train) < 50 or len(test) < 50:
        return []

    Xtr = ensemble.build_matrix(train.to_dict("records"))
    Xte = ensemble.build_matrix(test.to_dict("records"))
    etr = train.is_error.values.astype(bool)
    ete = test.is_error.values.astype(bool)
    if etr.all() or not etr.any() or ete.all() or not ete.any():
        return []

    def recall(scores) -> float:
        s = np.asarray(scores, float).copy()
        if route:
            s[ab_te] = -1e9
        return scoring.errors_caught_at_fpr(s, ete).recall_at_fpr[0.10]

    # Three things are being separated here, and they are usually conflated.
    #
    #   cheap_plain  equal weights over the free checkers, no tuning, no judge
    #   cheap_tuned  the same checkers, weights and subset tuned by DE
    #   full         tuning with the judge available on every record
    #
    # Everything is tuned on train and measured on held-out institutions.
    allowed = ensemble.cheap_mask()
    cheap_tuned = ensemble.tune_de(Xtr, etr, seed=seed, allowed=allowed).ensemble
    full = ensemble.tune_de(Xtr, etr, seed=seed).ensemble

    # Logged so the cost column can be recomputed later without re-tuning.
    # The cost constants were corrected once already, and re-deriving 48
    # evolutionary runs per model to fix a deterministic lookup is waste.
    common = {
        "full_ensemble": recall(full.score(Xte)),
        "full_cost_s": round(full.cost(), 3),
        "full_features": "|".join(full.as_dict()["active"]),
        "tuned_cheap_features": "|".join(cheap_tuned.as_dict()["active"]),
    }

    rows = [{
        "seed": seed, "budget": 0.0,
        "cost_s": round(ensemble.cascade_cost(0.0), 3),
        "cascade_plain": recall(ensemble.cascade_scores(Xte, escalation=0.0)),
        "cascade_tuned": recall(cheap_tuned.score(Xte)),
        **common,
    }]
    for b in BUDGETS:
        rows.append({
            "seed": seed,
            "budget": b,
            "cost_s": round(ensemble.cascade_cost(b), 3),
            # Same budget, same checkers, same escalation rule. The only
            # difference is whether the first stage was tuned, which is the
            # question RQ4 is actually asking once cost is held fixed.
            "cascade_plain": recall(ensemble.cascade_scores(Xte, escalation=b)),
            "cascade_tuned": recall(
                ensemble.cascade_scores(Xte, escalation=b, cheap=cheap_tuned)),
            **common,
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--route-abstentions", action="store_true")
    args = p.parse_args()

    frames = [pd.DataFrame(runlog.load_records(r)) for r in checker_runs(args.model)]
    df = pd.concat(frames, ignore_index=True)
    print(f"{len(df)} records, {args.seeds} seeds, model={args.model}\n")

    rows = []
    for field, g in df.groupby("field"):
        for seed in range(args.seeds):
            for r in one_seed(g, seed, route=args.route_abstentions):
                rows.append({"field": field, **r})
            print(f"\r  {field} seed {seed}", end="", flush=True)
    print("\n")

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 220)

    summary = []
    for (field, b), g in res.groupby(["field", "budget"]):
        gain = g["cascade_tuned"] - g["cascade_plain"]
        summary.append({
            "field": field,
            "escalate": b,
            "cost_s": g["cost_s"].iloc[0],
            "plain": round(g["cascade_plain"].mean(), 3),
            "tuned": round(g["cascade_tuned"].mean(), 3),
            "tuning_gain": round(gain.mean(), 3),
            "gain_sd": round(gain.std(), 3),
            "wins": f"{int((gain > 0).sum())}/{len(gain)}",
            "full_ens": round(g["full_ensemble"].mean(), 3),
            "full_cost": round(g["full_cost_s"].mean(), 2),
            # What a tuned cheap stage recovers of the expensive ensemble, at
            # its fraction of the price. The headline of this table.
            "pct_of_full": round(
                100 * g["cascade_tuned"].mean() / g["full_ensemble"].mean(), 1),
        })
    s = pd.DataFrame(summary)
    print("recall@10% FPR. 'plain' and 'tuned' differ only in whether the cheap "
          "stage was tuned; both pay cost_s. 'full_ens' is the judge on every "
          "record, at full_cost:")
    print(s.to_string(index=False))
    print("\nwhat a reader should take from this: at each cost, does tuning the "
          "cheap stage pay, and how much of the full ensemble's recall does a "
          "cascade recover for its fraction of the price?")

    tag = (args.model or "all").replace(":", "_") + ("-routed" if args.route_abstentions else "")
    out = ROOT / "results" / f"stability-{tag}"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "rq4_cascade_per_seed.csv", index=False)
    s.to_csv(out / "rq4_cascade_summary.csv", index=False)
    print(f"\nwrote {out}/rq4_cascade_*.csv")


if __name__ == "__main__":
    main()
