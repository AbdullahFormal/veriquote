"""Score the human validation of the error audit.

    python scripts/validation_agreement.py runs/_audit/validation_answers.json

Reports three things, because they answer different questions.

**Per-class agreement** is the diagnostic. A class that the reviewer rejects
most of the time is a broken rule, and it is visible here even on 13 cases,
which is why the sample is allocated equally rather than proportionally.

**Reweighted overall agreement** is the number for the paper. Equal allocation
over-represents the rare classes, so a raw mean across the sample would not
describe the 2,100 errors. Each class is reweighted by its share of the
population.

**Agreement on the claim** is the one that matters most. F27's headline is that
38.5% of errors are the registry being out of step with the report rather than
the model being wrong. That claim does not depend on telling
`registry_contradicts_text` from `abstained_label_absent`; it depends only on
whether a case belongs in that group at all. Collapsing to the binary gives the
agreement rate for the claim actually made, which is necessarily at least as
high as the per-class figure and is the honest statistic to quote for it.

Cohen's kappa is reported alongside raw agreement. With eight classes and a
skewed distribution, raw agreement alone flatters any classifier.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tbv import audit  # noqa: E402

DEFAULT = ROOT / "runs" / "_audit" / "validation_answers.json"


def kappa(pairs: list[tuple[str, str]]) -> float:
    """Cohen's kappa between machine and reviewer labels."""
    if not pairs:
        return float("nan")
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("answers", nargs="?", default=str(DEFAULT))
    args = p.parse_args()

    path = Path(args.answers)
    if not path.exists():
        raise SystemExit(
            f"{path} not found.\n"
            f"Open runs/_audit/validate.html, work through the cases, press "
            f"Export, and save the file into runs/_audit/."
        )

    obj = json.loads(path.read_text(encoding="utf-8"))
    answers = list(obj["answers"].values())
    population = obj.get("population", {})
    print(f"{len(answers)} of {obj.get('n_cases', '?')} cases reviewed "
          f"(saved {obj.get('saved', 'unknown')})\n")

    unsure = [a for a in answers if a["verdict"] == "unsure"]
    scored = [a for a in answers if a["verdict"] != "unsure"]
    print(f"unsure: {len(unsure)}  scorable: {len(scored)}")
    if not scored:
        raise SystemExit("nothing scorable yet")

    # ------------------------------------------------------------------
    # Per class
    # ------------------------------------------------------------------
    by_class: dict[str, list[dict]] = defaultdict(list)
    for a in scored:
        by_class[a["machine_class"]].append(a)

    print("\nper-class agreement. 'unsure' excluded from the rate and counted "
          "separately, since treating it as disagreement would punish honesty "
          "about genuinely unclear cases:")
    print(f"  {'class':<26} {'agree':>7} {'n':>4} {'unsure':>7} {'pop share':>10}")
    total_pop = sum(population.values()) or 1
    rows = []
    for cls in audit.CLASSES:
        items = by_class.get(cls, [])
        n_uns = sum(a["machine_class"] == cls for a in unsure)
        if not items and not n_uns:
            continue
        agree = sum(a["verdict"] == cls for a in items)
        rate = agree / len(items) if items else float("nan")
        share = population.get(cls, 0) / total_pop
        rows.append((cls, rate, len(items), share))
        flag = ""
        if items and rate < 0.70:
            flag = "   <-- rule needs revisiting"
        print(f"  {cls:<26} {rate:>6.1%} {len(items):>4} {n_uns:>7} "
              f"{share:>9.1%}{flag}")

    # ------------------------------------------------------------------
    # Reweighted overall
    # ------------------------------------------------------------------
    wsum = sum(s for _, _, _, s in rows if s > 0)
    weighted = (sum(r * s for _, r, n, s in rows if n and s > 0) / wsum
                if wsum else float("nan"))
    raw = sum(a["verdict"] == a["machine_class"] for a in scored) / len(scored)
    print(f"\nraw agreement over the sample:        {raw:.1%}")
    print(f"reweighted to population shares:      {weighted:.1%}   <-- quote this one")
    print(f"Cohen's kappa:                        "
          f"{kappa([(a['machine_class'], a['verdict']) for a in scored]):.3f}")

    # ------------------------------------------------------------------
    # The claim
    # ------------------------------------------------------------------
    def side(cls: str) -> str:
        return "registry" if cls in audit.NOT_MODEL_FAULT else "model"

    binary = [(side(a["machine_class"]), side(a["verdict"])) for a in scored]
    b_agree = sum(a == b for a, b in binary) / len(binary)
    print(f"\nagreement on F27's actual claim (is this the registry being out of "
          f"step, or the model being wrong?):")
    print(f"  {b_agree:.1%}  kappa {kappa(binary):.3f}  n={len(binary)}")

    confusion = Counter((a, b) for a, b in binary if a != b)
    if confusion:
        print("  disagreements:")
        for (m, h), n in confusion.most_common():
            print(f"    machine said {m:<9} reviewer said {h:<9} {n}")

    # ------------------------------------------------------------------
    # Where the reviewer disagreed, in full, for following up
    # ------------------------------------------------------------------
    diffs = [a for a in scored if a["verdict"] != a["machine_class"]]
    if diffs:
        print(f"\n{len(diffs)} disagreements in detail:")
        for a in diffs:
            note = f"  note: {a['note']}" if a.get("note") else ""
            print(f"  {a['barcode']:<14} {a['field']:<10} "
                  f"machine={a['machine_class']:<26} you={a['verdict']}{note}")
    if unsure:
        print(f"\n{len(unsure)} marked unsure:")
        for a in unsure:
            note = f"  note: {a['note']}" if a.get("note") else ""
            print(f"  {a['barcode']:<14} {a['field']:<10} "
                  f"machine={a['machine_class']}{note}")


if __name__ == "__main__":
    main()
