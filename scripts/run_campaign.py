"""Run the whole experimental matrix, resumably.

    python scripts/run_campaign.py --scope reduced --dry-run
    python scripts/run_campaign.py --scope reduced

Walks field x condition x model, skipping work already done, and survives
interruption: every cell resumes where it stopped, so a closed editor or a
Windows update costs minutes rather than the campaign.

Scopes exist because the matrix is not uniform in value. The three-condition
comparison (RQ2) only needs one field to be meaningful, while RQ1 wants breadth
across fields. `reduced` spends compute accordingly; `full` runs everything.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tbv import backend, data, runlog  # noqa: E402

CONDITIONS = ("direct", "cite", "retrieve_cite")


@dataclass(frozen=True)
class Cell:
    field: str
    condition: str
    model: str

    @property
    def run_name(self) -> str:
        return f"{self.field}-{self.condition}-{self.model.replace(':', '_')}-think_off"


def plan(scope: str, models: list[str]) -> list[Cell]:
    if scope == "full":
        return [Cell(f, c, m) for f in data.PRIMARY for c in CONDITIONS for m in models]

    # Reduced: the full condition comparison on T only, since RQ2 is a
    # within-field question and T has the cleanest evidence spans (F10).
    # Grade and histology run cite-only, which is enough for RQ1 breadth and
    # for RQ3/RQ4 to have data from more than one field.
    cells = [Cell("t", c, m) for c in CONDITIONS for m in models]
    cells += [Cell(f, "cite", m) for f in ("grade", "histology") for m in models]
    return cells


def already_done(cell: Cell, n: int, split: str, seed: int) -> int:
    rid = runlog.find_resumable(
        cell.run_name,
        {"field": cell.field, "condition": cell.condition, "model": cell.model,
         "split": split, "seed": seed, "n": n, "think": "off"},
        ("field", "condition", "model", "split", "seed", "n", "think"),
    )
    return len(runlog.completed_keys(rid)) if rid else 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scope", choices=["reduced", "full"], default="reduced")
    p.add_argument("--models", nargs="+", default=["qwen3:8b"])
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--split", default="val", choices=["train", "val", "test", "all"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--sec-per-call", type=float, default=3.8,
                   help="for the estimate only; measured with think=off (F15)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    cells = plan(args.scope, args.models)
    done = {c: already_done(c, args.n, args.split, args.seed) for c in cells}
    outstanding = sum(max(0, args.n - done[c]) for c in cells)

    speedup = 2.0 if args.workers >= 2 else 1.0
    hours = outstanding * args.sec_per_call / speedup / 3600

    print(f"scope={args.scope}  models={args.models}  n={args.n}  split={args.split}")
    print(f"{len(cells)} cells, {outstanding} extractions outstanding")
    print(f"estimate: {hours:.1f} GPU-hours at {args.sec_per_call}s/call "
          f"with {args.workers} worker(s)\n")

    for c in cells:
        mark = "done" if done[c] >= args.n else f"{done[c]}/{args.n}"
        print(f"  {c.field:10s} {c.condition:14s} {c.model:12s} {mark}")

    if args.dry_run:
        print("\n(dry run)")
        return

    if not backend.available():
        raise SystemExit("\nOllama unreachable on localhost:11434")

    started = time.time()
    for i, c in enumerate(cells, 1):
        if done[c] >= args.n:
            print(f"\n[{i}/{len(cells)}] {c.run_name}: already complete")
            continue
        print(f"\n[{i}/{len(cells)}] {c.run_name}")
        cmd = [
            sys.executable, str(ROOT / "scripts" / "run_extraction.py"),
            "--field", c.field, "--condition", c.condition, "--model", c.model,
            "--n", str(args.n), "--split", args.split, "--seed", str(args.seed),
            "--workers", str(args.workers), "--think", "off", "--resume",
        ]
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            # Keep going: one failed cell should not abandon the campaign, and
            # the partial records it wrote are still usable.
            print(f"  !! cell failed (exit {result.returncode}); continuing")

    print(f"\ncampaign finished in {(time.time() - started) / 3600:.2f} h")


if __name__ == "__main__":
    main()
