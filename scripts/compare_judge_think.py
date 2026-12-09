"""Does test-time reasoning make the LLM judge a better checker?

F15 answered this for extraction: reasoning cost 5.4x and bought nothing. The
judge is a different task -- it weighs a claim against a quote rather than
reading a report -- so the answer does not transfer, and the judge is the one
checker expensive enough for the question to matter.

What counts as "better" here is detection quality, not verdict agreement. Two
regimes could disagree on individual records and still rank errors equally well,
or agree closely while one is better calibrated. So both are measured, and
AUROC is the figure that decides.

    python scripts/compare_judge_think.py --run <extraction_run_id> --n 200
"""

from __future__ import annotations

import argparse
import statistics as st
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbv import backend, runlog, scoring  # noqa: E402
from tbv.checkers import judge  # noqa: E402


def judge_both(record: dict, off_client, on_client) -> tuple:
    """Score one record under both regimes back to back.

    Paired per record rather than as two separate passes: it keeps partial runs
    usable (every line on disk is a complete comparison), and it removes any
    drift between the two sweeps.
    """
    off = judge.check(record["evidence"], record["field"], record["predicted"], off_client)
    on = judge.check(record["evidence"], record["field"], record["predicted"], on_client)
    return off, on


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    source = runlog.load_records(args.run)
    usable = [r for r in source if r.get("evidence") and r.get("predicted")]
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(usable), size=min(args.n, len(usable)), replace=False)
    records = [usable[i] for i in sorted(idx)]

    field = records[0]["field"]
    is_error = np.array(
        [not scoring.match(r["predicted"], r["gold"], field) for r in records], bool
    )
    print(f"{len(records)} records from {args.run}, {is_error.sum()} errors "
          f"({is_error.mean():.1%})\n")

    config = {
        "source_run": args.run, "model": args.model, "n": len(records),
        "seed": args.seed, "workers": args.workers, "field": field,
    }
    # Collected under the lock so the three stay index-aligned; threads finish
    # out of order, so the original record order cannot be relied on.
    paired: list[tuple[bool, object, object]] = []
    lock = threading.Lock()
    t_start = time.time()

    with runlog.Run(f"judge-think-compare-{field}", config) as run:
        off_clients = [backend.Ollama(args.model, think=False) for _ in range(args.workers)]
        on_clients = [backend.Ollama(args.model, think=True) for _ in range(args.workers)]

        def work(pair) -> None:
            i, r = pair
            w = i % args.workers
            off, on = judge_both(r, off_clients[w], on_clients[w])
            err = not scoring.match(r["predicted"], r["gold"], field)
            with lock:
                paired.append((err, off, on))
                k = len(paired)
                run.log({
                    "barcode": r["barcode"], "field": field,
                    "gold": r["gold"], "predicted": r["predicted"],
                    "is_error": not scoring.match(r["predicted"], r["gold"], field),
                    "off_verdict": off.verdict, "off_score": off.score,
                    "off_latency_s": off.latency_s,
                    "on_verdict": on.verdict, "on_score": on.score,
                    "on_latency_s": on.latency_s,
                })
                el = time.time() - t_start
                print(f"\r  {k}/{len(records)}  off={off.latency_s:5.1f}s on={on.latency_s:6.1f}s  "
                      f"elapsed {el / 60:4.1f}m  eta {el / k * (len(records) - k) / 60:4.1f}m",
                      end="", flush=True)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(work, enumerate(records)))
        print()

        is_error = np.array([p[0] for p in paired], bool)
        results = {"off": [p[1] for p in paired], "on": [p[2] for p in paired]}

        print(f"\n{'regime':8s} {'AUROC':>6s} {'recall@10%':>11s} {'(actual fpr)':>13s} "
              f"{'mean s':>8s} {'unparsed':>9s}")
        summary = {}
        for label in ("off", "on"):
            res = results[label]
            scores = np.array([x.score for x in res], float)
            d = scoring.errors_caught_at_fpr(scores, is_error)
            lat = st.mean(x.latency_s for x in res)
            bad = sum(not x.parsed for x in res)
            summary[label] = (d.auroc, d.recall_at_fpr[0.10], lat)
            print(f"{label:8s} {d.auroc:6.3f} {d.recall_at_fpr[0.10]:11.3f} "
                  f"{d.achieved_fpr[0.10]:13.3f} {lat:8.2f} {bad:9d}")

        agree = np.mean([a.verdict == b.verdict
                         for a, b in zip(results["off"], results["on"])])
        print(f"\nverdict agreement: {agree:.3f}")

        # The decision rests on AUROC: a difference that spans zero means
        # reasoning is not buying detection quality, whatever it costs.
        a = np.array([x.score for x in results["on"]], float)
        b = np.array([x.score for x in results["off"]], float)
        rng2 = np.random.default_rng(1)
        boots = []
        for _ in range(2000):
            k = rng2.integers(0, len(records), len(records))
            if is_error[k].all() or not is_error[k].any():
                continue
            boots.append(scoring.auroc(a[k], is_error[k]) - scoring.auroc(b[k], is_error[k]))
        lo, hi = np.quantile(boots, [0.025, 0.975])
        diff = summary["on"][0] - summary["off"][0]
        verdict = "SIGNIFICANT" if (lo > 0 or hi < 0) else "not significant"
        print(f"AUROC difference (on - off): {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]  {verdict}")
        print(f"cost ratio: {summary['on'][2] / summary['off'][2]:.1f}x")

        run.finish("complete",
                   auroc_on=round(summary["on"][0], 4),
                   auroc_off=round(summary["off"][0], 4),
                   verdict_agreement=round(float(agree), 4))
        print(f"\nrun: {run.dir}")


if __name__ == "__main__":
    main()
