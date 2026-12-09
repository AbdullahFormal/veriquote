"""How much of the RQ4 result is the seed?

F20 reports one split and one tuning seed. Three conclusions rest on it: the
ensemble is not worth its cost on T, is worth it on grade, and actively hurts on
histology. Each is a comparison between numbers a few points apart, so before
any of them is written down it is worth knowing how far they move when only the
seed changes.

The seed controls both the institution assignment and the optimiser, so this
varies the two together, which is the honest question: would a different run of
the same procedure have reached the same conclusion?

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

from tbv import ensemble, runlog, scoring, splits  # noqa: E402


def checker_runs(model: str | None = None, judge: str = "qwen3:8b") -> list[str]:
    """Checker runs, optionally for one extraction model.

    The filter is not optional in practice: without it, runs from different
    extraction models are concatenated within a field, and the ensemble is then
    tuned on a mixture of two models' error distributions. That measures
    nothing anyone asked about.
    """
    seen, out = set(), []
    for m in runlog.list_runs():
        c = m.get("config", {})
        if "checkers" not in m["name"] or not c.get("judge_model"):
            continue
        if m["n_records"] != 500:
            continue
        source = c.get("source_config") or {}
        if model and source.get("model") != model:
            continue
        # One judge at a time: the cross-family judge runs (llama3.1) score the
        # same source runs and would otherwise replace the primary ones.
        if c.get("judge_model") != judge:
            continue
        key = c.get("source_run")
        if key not in seen:
            seen.add(key)
            out.append(m["run_id"])
    return out


def one_seed(g: pd.DataFrame, seed: int, route: bool = False) -> dict[str, float]:
    """With `route`, abstentions ("not stated") are flagged by a free rule
    before any checker runs: every one is wrong, because every record carries a
    registry value, so the rule costs nothing and raises no false alarm.
    Checkers and ensembles are then tuned on answered records only and rank the
    answered test records below the routed abstentions."""
    assignment = splits.institution_split(g, fracs=(0.6, 0.0, 0.4), seed=seed)
    train = g[assignment == splits.TRAIN]
    test = g[assignment == splits.TEST]
    ab_te = test.abstained.astype(bool).values
    if route:
        train = train[~train.abstained.astype(bool)]
    if len(train) < 50 or len(test) < 50:
        return {}

    Xtr = ensemble.build_matrix(train.to_dict("records"))
    Xte = ensemble.build_matrix(test.to_dict("records"))
    etr = train.is_error.values.astype(bool)
    ete = test.is_error.values.astype(bool)
    if etr.all() or not etr.any() or ete.all() or not ete.any():
        return {}

    def routed(scores):
        s = np.asarray(scores, float).copy()
        if route:
            s[ab_te] = -1e9
        return s

    def test_recall(res) -> float:
        d = scoring.errors_caught_at_fpr(routed(res.ensemble.score(Xte)), ete)
        return d.recall_at_fpr[0.10]

    out = {
        "best_single": test_recall(ensemble.baseline_best_single(Xtr, etr)),
        "logistic": test_recall(ensemble.baseline_logistic(Xtr, etr, seed=seed)),
        "differential_evolution": test_recall(ensemble.tune_de(Xtr, etr, seed=seed)),
    }
    # The cascade is the prevailing design in the verification literature and
    # the strongest objection to tuning a parallel combination at all, so it is
    # reported at every budget rather than at one convenient setting. It has no
    # fitted weights, only a budget, so it applies straight to the test matrix.
    for b in (0.10, 0.25):
        d = scoring.errors_caught_at_fpr(
            routed(ensemble.cascade_scores(Xte, escalation=b)), ete)
        out[f"cascade@{b:.2f}"] = d.recall_at_fpr[0.10]
    if route:
        out["rule_only"] = scoring.errors_caught_at_fpr((~ab_te).astype(float), ete).recall_at_fpr[0.10]
        gi = ensemble.FEATURES.index("nli_general")
        out["rule+general_nli"] = scoring.errors_caught_at_fpr(routed(Xte[:, gi]), ete).recall_at_fpr[0.10]
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--model", default=None, help="extraction model to analyse")
    p.add_argument("--route-abstentions", action="store_true",
                   help="flag abstentions by rule; tune and rank checkers on answered records")
    args = p.parse_args()

    frames = []
    for rid in checker_runs(args.model):
        d = pd.DataFrame(runlog.load_records(rid))
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    print(f"{len(df)} records, {args.seeds} seeds\n")
    rows = []
    for field, g in df.groupby("field"):
        for seed in range(args.seeds):
            r = one_seed(g, seed, route=args.route_abstentions)
            if r:
                rows.append({"field": field, "seed": seed, **r})
            print(f"\r  {field} seed {seed}", end="", flush=True)
    print("\n")

    res = pd.DataFrame(rows)
    # Taken from the data rather than hardcoded. The list was fixed at three
    # names, so the cascade baseline was computed every seed and then dropped
    # before it reached the summary.
    methods = [c for c in res.columns if c not in ("field", "seed")]

    summary = []
    for field, g in res.groupby("field"):
        row = {"field": field, "n_seeds": len(g)}
        for m in methods:
            row[f"{m}_mean"] = round(g[m].mean(), 3)
            row[f"{m}_sd"] = round(g[m].std(), 3)
        # Two claims under test, and the second is the harder one. Beating the
        # best single checker says tuning does something; beating the cascade
        # says the parallel combination is worth its complexity, which is the
        # objection the verification literature actually raises.
        for label, ref in (("vs_best_single", "best_single"),
                           ("vs_cascade", "cascade@0.25")):
            if ref not in g:
                continue
            gain = g["differential_evolution"] - g[ref]
            row[f"DE_{label}_mean"] = round(gain.mean(), 3)
            row[f"DE_{label}_sd"] = round(gain.std(), 3)
            row[f"DE_{label}_wins"] = f"{int((gain > 0).sum())}/{len(gain)}"
        summary.append(row)

    s = pd.DataFrame(summary)
    pd.set_option("display.width", 250)
    print("per-seed test recall@10%, mean (sd):")
    cols = ["field", "n_seeds"] + [f"{m}_{x}" for m in methods for x in ("mean", "sd")]
    print(s[cols].to_string(index=False))
    print("\ndoes the tuned ensemble beat its competitors?")
    gain_cols = ["field"] + [c for c in s.columns if c.startswith("DE_")]
    print(s[gain_cols].to_string(index=False))
    print(f"\ncascade cost per report, for reading the gains against: "
          f"{ensemble.cascade_cost(0.10):.3f}s at 10% escalation, "
          f"{ensemble.cascade_cost(0.25):.3f}s at 25%, "
          f"against {ensemble.DEFAULT_COSTS['judge_score']:.2f}s for the judge alone")

    # Per model: both runs previously wrote the same filenames, so the second
    # silently overwrote the first.
    tag = (args.model or "all").replace(":", "_") + ("-routed" if args.route_abstentions else "")
    out = ROOT / "results" / f"stability-{tag}"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "rq4_stability_per_seed.csv", index=False)
    s.to_csv(out / "rq4_stability_summary.csv", index=False)
    print(f"\nwrote {out}/rq4_stability_*.csv")


if __name__ == "__main__":
    main()
