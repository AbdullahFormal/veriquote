"""Measure whether concurrent requests raise throughput on this hardware.

At ~20 s per extraction the full experimental matrix is ~231 GPU-hours. The GPU
drops to 555 MHz between calls while Python does span-checking and prompt
building, so some of that wall-clock is simply idle. The question is whether
Ollama can overlap requests given only ~1.8 GB of VRAM headroom once a 6.2 GB
model is resident -- each concurrent sequence needs its own KV cache, and if
they do not fit, Ollama serialises them and concurrency buys nothing.

Answering this costs minutes and decides whether days of compute are affordable,
so it runs before the campaign rather than after.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbv import backend, data, prompts, schema  # noqa: E402


def one(model: backend.Ollama, field: str, text: str, json_schema: dict) -> float:
    system, user = prompts.build(field, text, prompts.CITE)
    t0 = time.time()
    model.generate(system, user, json_schema)
    return time.time() - t0


def bench(texts: list[str], field: str, model_name: str, workers: int) -> dict:
    json_schema = schema.json_schema(True)
    # One client per worker: the backend holds no mutable state, but separate
    # instances keep any future connection handling honest.
    models = [backend.Ollama(model_name, seed=0) for _ in range(workers)]

    t0 = time.time()
    if workers == 1:
        lat = [one(models[0], field, t, json_schema) for t in texts]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            lat = list(pool.map(
                lambda it: one(models[it[0] % workers], field, it[1], json_schema),
                enumerate(texts),
            ))
    wall = time.time() - t0

    return {
        "workers": workers,
        "n": len(texts),
        "wall_s": round(wall, 1),
        "throughput_per_min": round(60 * len(texts) / wall, 2),
        "mean_latency_s": round(statistics.mean(lat), 2),
        "p90_latency_s": round(sorted(lat)[int(0.9 * len(lat)) - 1], 2),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--field", default="t")
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4])
    args = p.parse_args()

    if not backend.available():
        raise SystemExit("Ollama unreachable on localhost:11434")

    df = data.cohort(data.load(), args.field)
    texts = df.sample(args.n, random_state=0).text.tolist()

    print(f"model={args.model} field={args.field} n={args.n} per setting\n")
    rows = []
    for w in args.workers:
        r = bench(texts, args.field, args.model, w)
        rows.append(r)
        print(f"  workers={w}: {r['wall_s']}s wall, "
              f"{r['throughput_per_min']}/min, "
              f"mean {r['mean_latency_s']}s, p90 {r['p90_latency_s']}s")

    base = rows[0]["throughput_per_min"]
    print("\nspeedup vs serial:")
    for r in rows:
        gain = r["throughput_per_min"] / base
        hours_full = 40500 / (r["throughput_per_min"] * 60)
        print(f"  workers={r['workers']}: {gain:.2f}x  "
              f"-> full matrix {hours_full:.0f} GPU-h ({hours_full / 24:.1f} days)")

    print("\nNote: OLLAMA_NUM_PARALLEL must be set for the server to overlap "
          "requests. If speedup is ~1.0x, the server is serialising them.")


if __name__ == "__main__":
    main()
