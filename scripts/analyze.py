"""Turn completed runs into the result tables (RQ1-RQ4).

    python scripts/analyze.py --runs checkers-A checkers-B --rq 1 2 3 4

Reads checker runs, which already carry the gold label, the prediction and every
checker score, and emits one table per research question. Nothing here calls a
model: analysis is deliberately cheap and repeatable so a changed decision costs
seconds rather than GPU hours.

Every headline figure carries a percentile bootstrap interval. A single accuracy
number on a few hundred reports is not a result.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbv import data, ensemble, runlog, scoring, splits  # noqa: E402

CHECKERS = ["span_score", "nli_general", "nli_medical", "judge_score"]


def load(run_ids: list[str]) -> pd.DataFrame:
    frames = []
    for rid in run_ids:
        df = pd.DataFrame(runlog.load_records(rid))
        df["run_id"] = rid
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _ci(mask: np.ndarray) -> str:
    point, lo, hi = scoring.bootstrap_ci(mask.astype(float))
    return f"{point:.3f} [{lo:.3f}, {hi:.3f}]"


def rq1(df: pd.DataFrame) -> pd.DataFrame:
    """Extraction accuracy per field and model."""
    rows = []
    for (field, model, cond), g in df.groupby(["field", "model", "condition"]):
        strict = g.apply(lambda r: scoring.exact_match(r.predicted, r.gold), axis=1)
        if field == "histology":
            lenient = g.apply(lambda r: scoring.histology_match(r.predicted, r.gold), axis=1)
        else:
            lenient = strict
        rows.append({
            "field": field, "model": model, "condition": cond, "n": len(g),
            "exact": _ci(strict.values),
            "lenient": _ci(lenient.values) if field == "histology" else "-",
            "macro_f1": round(scoring.macro_f1(list(g.predicted), list(g.gold)), 3),
            "abstained": round(g.abstained.mean(), 3),
        })
    return pd.DataFrame(rows).sort_values(["field", "model", "condition"])


def rq2(df: pd.DataFrame) -> pd.DataFrame:
    """Does demanding evidence, or retrieving first, change accuracy -- and are
    the quotes real?"""
    rows = []
    for (field, model), g in df.groupby(["field", "model"]):
        for cond, sub in g.groupby("condition"):
            has_ev = sub.evidence.notna() & (sub.evidence.astype(str).str.len() > 0)
            located = sub.span_score.fillna(0) >= 0.85
            supported = sub.nli_general.fillna(0) >= 0.5
            rows.append({
                "field": field, "model": model, "condition": cond, "n": len(sub),
                "accuracy": _ci(sub.exact_match.values.astype(bool)),
                "quote_given": round(has_ev.mean(), 3),
                "quote_exists": round(located.mean(), 3),
                "quote_supports": round((located & supported).mean(), 3),
            })
    return pd.DataFrame(rows).sort_values(["field", "model", "condition"])


def rq3(df: pd.DataFrame) -> pd.DataFrame:
    """Which checker best flags a wrong extraction?"""
    rows = []
    for (field, cond), g in df.groupby(["field", "condition"]):
        is_error = g.is_error.values.astype(bool)
        if is_error.all() or not is_error.any():
            continue
        for checker in CHECKERS:
            if checker not in g or g[checker].isna().all():
                continue
            scores = g[checker].fillna(0.5).values.astype(float)
            d = scoring.errors_caught_at_fpr(scores, is_error)
            rows.append({
                "field": field, "condition": cond, "checker": checker,
                "n": d.n, "errors": d.n_errors,
                "auroc": round(d.auroc, 3),
                "recall@5%": round(d.recall_at_fpr[0.05], 3),
                "recall@10%": round(d.recall_at_fpr[0.10], 3),
                "recall@20%": round(d.recall_at_fpr[0.20], 3),
            })
    return pd.DataFrame(rows).sort_values(["field", "condition", "recall@10%"],
                                          ascending=[True, True, False])


def rq4(df: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tuned ensemble against the baselines, tuned on train and reported on test.

    The split is by institution, so an ensemble cannot win by memorising a
    hospital's template.
    """
    tuned_rows, front_rows = [], []
    for field, g in df.groupby("field"):
        if "split" in g and g.split.nunique() > 1:
            train, test = g[g.split == "train"], g[g.split == "test"]
        else:
            # Every record here already comes from one split of the campaign, so
            # a second split is needed to tune and report on different hospitals.
            #
            # It must be the same greedy, size-balanced assignment used to build
            # the campaign splits. Taking the alphabetically first 60% of site
            # codes, as this did originally, is not a split but an ordering: TSS
            # codes correlate with cancer type and with contributing centre, so
            # it produced halves of unequal difficulty and histology scored
            # higher on test than on train.
            assignment = splits.institution_split(g, fracs=(0.6, 0.0, 0.4), seed=seed)
            train, test = g[assignment == splits.TRAIN], g[assignment == splits.TEST]
        if len(train) < 50 or len(test) < 50:
            continue

        Xtr = ensemble.build_matrix(train.to_dict("records"))
        Xte = ensemble.build_matrix(test.to_dict("records"))
        etr = train.is_error.values.astype(bool)
        ete = test.is_error.values.astype(bool)

        methods = {
            "best_single": ensemble.baseline_best_single(Xtr, etr),
            "mean": ensemble.baseline_mean(Xtr, etr),
            "logistic": ensemble.baseline_logistic(Xtr, etr, seed=seed),
            "genetic_algorithm": ensemble.tune_ga(Xtr, etr, seed=seed),
            "differential_evolution": ensemble.tune_de(Xtr, etr, seed=seed),
        }
        for name, res in methods.items():
            d = scoring.errors_caught_at_fpr(res.ensemble.score(Xte), ete)
            tuned_rows.append({
                "field": field, "method": name,
                "train_recall@10%": round(res.recall, 3),
                "test_recall@10%": round(d.recall_at_fpr[0.10], 3),
                "test_auroc": round(d.auroc, 3),
                "cost_s_per_report": round(res.cost_s, 3),
                "features": ",".join(res.ensemble.as_dict()["active"]),
            })

        # Cascade baseline across escalation budgets, on the same axes as the
        # NSGA-II front so the two curves can be read against each other. A
        # cascade has no fitted weights, so it is applied to the test matrix
        # directly rather than through Ensemble.score.
        for b in (0.0, 0.05, 0.10, 0.25, 0.50, 1.0):
            d = scoring.errors_caught_at_fpr(
                ensemble.cascade_scores(Xte, escalation=b), ete)
            front_rows.append({
                "field": field,
                "method": f"cascade@{b:.2f}",
                "cost_s_per_report": round(ensemble.cascade_cost(b), 3),
                "train_recall@10%": None,
                "test_recall@10%": round(d.recall_at_fpr[0.10], 3),
                "features": "cheap+escalate",
            })

        for point in ensemble.tune_nsga2(Xtr, etr, seed=seed):
            d = scoring.errors_caught_at_fpr(point.ensemble.score(Xte), ete)
            front_rows.append({
                "field": field,
                "method": "nsga2",
                "cost_s_per_report": round(point.cost_s, 3),
                "train_recall@10%": round(point.recall, 3),
                "test_recall@10%": round(d.recall_at_fpr[0.10], 3),
                "features": ",".join(point.ensemble.as_dict()["active"]),
            })

    return pd.DataFrame(tuned_rows), pd.DataFrame(front_rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--rq", nargs="+", type=int, default=[1, 2, 3, 4])
    p.add_argument("--out", default="")
    args = p.parse_args()

    df = load(args.runs)
    print(f"{len(df)} records from {df.run_id.nunique()} run(s), "
          f"fields={sorted(df.field.unique())}\n")

    tables: dict[str, pd.DataFrame] = {}
    if 1 in args.rq:
        tables["rq1_extraction"] = rq1(df)
    if 2 in args.rq:
        tables["rq2_evidence"] = rq2(df)
    if 3 in args.rq and "is_error" in df:
        tables["rq3_checkers"] = rq3(df)
    if 4 in args.rq and "is_error" in df:
        tuned, front = rq4(df)
        tables["rq4_ensemble"] = tuned
        tables["rq4_pareto_front"] = front

    for name, table in tables.items():
        print(f"=== {name} ===")
        print(table.to_string(index=False) if len(table) else "(no rows)")
        print()

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(out / f"{name}.csv", index=False)
        print(f"wrote {len(tables)} tables to {out}")


if __name__ == "__main__":
    main()
