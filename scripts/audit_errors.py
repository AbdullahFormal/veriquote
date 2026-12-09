"""RQ5: classify every wrong extraction by cause, deterministically.

    python scripts/audit_errors.py
    python scripts/audit_errors.py --runs-glob "20261012-*checkers*" --out audit

Reads the checker runs, joins each record back to its report text, and assigns
one mechanical class per error (see `tbv.audit`). No model is involved: the
classification rests on whether the registry's value can be found in the report
by liberal string matching.

Two things make the output trustworthy rather than merely automatic.

**The extractor validates itself on the correct records.** Where the model got
the answer right *and* quoted locatable evidence, the value is in the report by
construction -- the model read it there. So the stated-value extractor should
recover it in nearly every such case. That rate is the extractor's recall,
measured on thousands of cases, with no human labelling and no circularity. If
it came out low, `label_unsupported` would be an artefact of a weak extractor
and the headline claim would be void. It is printed first, before any result,
so the number cannot be read without it.

**The validation sample is exported for a human.** `--sample N` writes a
stratified sample with the report excerpt, so the classification can be checked
by someone who is not a language model. That is the point: the study argues
model output needs verification, so its own error analysis cannot rest on
model output alone.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tbv import audit, data, runlog  # noqa: E402


def load_checker_records(pattern: str) -> list[dict]:
    rows: list[dict] = []
    for d in sorted(glob.glob(str(runlog.RUNS / pattern))):
        if runlog.is_secondary(d):
            continue
        path = Path(d) / "records.jsonl"
        if not path.exists():
            continue
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # truncated final line from a killed process
    return rows


def extractor_recall(records: list[dict], text_by_barcode: dict[str, str]) -> dict:
    """Recall of the stated-value extractor, measured without human labels.

    Ground truth comes from the model's own correct answers: a correct
    extraction with locatable evidence means the value is in the report, so the
    extractor ought to find it.

    One exclusion is necessary and is itself a result. Where the model quoted a
    tumour size or an invasion finding and named no category at all, it derived
    the answer by applying a staging rule rather than reading it off. The
    category is genuinely absent from the text, so the extractor finding
    nothing is correct. Counting those as misses understated its recall by
    about ten points on T and hid the derivation behaviour entirely. They are
    counted and reported separately rather than dropped silently.
    """
    hits: dict[str, list[int]] = defaultdict(list)
    derived: dict[str, int] = defaultdict(int)
    for r in records:
        if r.get("is_error") or not r.get("evidence"):
            continue
        if (r.get("span_score") or 0.0) < audit.SPAN_THRESHOLD:
            continue
        text = text_by_barcode.get(r["barcode"])
        if text is None:
            continue
        found = audit.value_supported(text, r.get("gold"), r["field"])
        if found is None:
            continue
        if not audit.quotes_a_value(r.get("evidence"), r["field"]):
            derived[r["field"]] += 1
            continue
        hits[r["field"]].append(int(bool(found)))
    return {
        f: {"n": len(v), "recall": round(sum(v) / len(v), 4),
            "derived_excluded": derived.get(f, 0)}
        for f, v in sorted(hits.items()) if v
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-glob", default="*checkers*",
                   help="which checker runs to audit; default is all of them, "
                        "which double-counts if a source run was scored twice")
    p.add_argument("--latest-only", action="store_true", default=True,
                   help="keep only the most recent checker run per source run")
    p.add_argument("--out", default="audit",
                   help="output stem under runs/_audit/")
    p.add_argument("--sample", type=int, default=120,
                   help="size of the stratified human-validation sample")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    df = data.load()
    text_by_barcode = dict(zip(df.barcode, df.text))
    print(f"{len(text_by_barcode)} reports available for joining")

    # Keep one checker run per source run. The same extraction has been scored
    # several times as checkers were added or fixed, and counting an error once
    # per scoring pass would weight some cells three times heavier than others.
    runs: dict[str, Path] = {}
    for d in sorted(d for d in glob.glob(str(runlog.RUNS / args.runs_glob)) if not runlog.is_secondary(d)):
        path = Path(d)
        if not (path / "records.jsonl").exists():
            continue
        source = path.name.split("checkers-", 1)[-1]
        runs[source] = path  # sorted order means last wins = most recent
    print(f"{len(runs)} source runs, newest scoring pass each")

    records: list[dict] = []
    for path in runs.values():
        # Through runlog so correctness comes from the current scorer, not from
        # whichever scorer version wrote the run file.
        records.extend(runlog.load_records(path.name))

    missing = sum(r["barcode"] not in text_by_barcode for r in records)
    print(f"{len(records)} records, {missing} without report text")

    # ------------------------------------------------------------------
    # The extractor's own recall, before any result it is used to produce.
    # ------------------------------------------------------------------
    rec = extractor_recall(records, text_by_barcode)
    print("\nstated-value extractor recall, measured on correct extractions "
          "with locatable evidence:")
    for field, v in rec.items():
        flag = "" if v["recall"] >= 0.95 else "   <-- too low to support a claim"
        print(f"  {field:<10} {v['recall']:.3f}  (n={v['n']}, "
              f"{v['derived_excluded']} derived not read){flag}")

    errors = [r for r in records
              if r.get("is_error") and r["barcode"] in text_by_barcode]
    print(f"\n{len(errors)} errors to classify")

    audits = [audit.classify(r, text_by_barcode[r["barcode"]]) for r in errors]

    out_dir = runlog.RUNS / "_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.out}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(audits[0].as_row()))
        w.writeheader()
        for a in audits:
            w.writerow(a.as_row())

    # ------------------------------------------------------------------
    # Tallies
    # ------------------------------------------------------------------
    overall = Counter(a.mechanical_class for a in audits)
    print(f"\nmechanical class, all {len(audits)} errors:")
    for cls in audit.CLASSES:
        n = overall[cls]
        print(f"  {cls:<22} {n:>5}  {n / len(audits):6.1%}")

    by_field: dict[str, Counter] = defaultdict(Counter)
    for a in audits:
        by_field[a.field][a.mechanical_class] += 1

    print("\nby field (row shares):")
    for field, c in sorted(by_field.items()):
        tot = sum(c.values())
        print(f"\n  {field}  (n={tot})")
        for cls in audit.CLASSES:
            if c[cls]:
                print(f"    {cls:<26} {c[cls]:>5}  {c[cls] / tot:6.1%}")

    print("\nshare of errors where the registry, not the model, is out of step "
          "with the report:")
    for model in sorted({a.model for a in audits}):
        sub = [a for a in audits if a.model == model]
        n = sum(a.mechanical_class in audit.NOT_MODEL_FAULT for a in sub)
        print(f"  {model:<14} {n}/{len(sub)}  {n / len(sub):.1%}")
    tot_nm = sum(a.mechanical_class in audit.NOT_MODEL_FAULT for a in audits)
    print(f"  {'overall':<14} {tot_nm}/{len(audits)}  {tot_nm / len(audits):.1%}")

    # Histology's disagreements are dominated by ICD-O-3 phrasing rather than
    # by disagreement about the patient, and the two must not be reported as
    # one number. The shared-term flag separates the candidates mechanically;
    # ruling on them is Q2.
    contra = [a for a in audits if a.mechanical_class == "registry_contradicts_text"]
    if contra:
        print(f"\nof {len(contra)} cases where the report states the model's value "
              f"and never the registry's:")
        for field in sorted({a.field for a in contra}):
            sub = [a for a in contra if a.field == field]
            voc = sum(a.shares_term_with_gold for a in sub)
            print(f"  {field:<10} {len(sub):>4} cases, {voc:>4} share a term with "
                  f"the registry label ({voc / len(sub):.0%}) -> vocabulary candidates")

    summary = {
        "n_errors": len(audits),
        "extractor_recall": rec,
        "overall": dict(overall),
        "by_field": {f: dict(c) for f, c in by_field.items()},
    }
    (out_dir / f"{args.out}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Human-validation sample, stratified over class x field
    # ------------------------------------------------------------------
    if args.sample:
        import random
        rng = random.Random(args.seed)
        strata: dict[tuple, list] = defaultdict(list)
        for a in audits:
            strata[(a.mechanical_class, a.field)].append(a)
        per = max(1, args.sample // max(1, len(strata)))
        picked = []
        for key, items in sorted(strata.items()):
            picked.extend(rng.sample(items, min(per, len(items))))
        rng.shuffle(picked)

        val_path = out_dir / f"{args.out}_validation.csv"
        with val_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "n", "barcode", "field", "registry_says", "model_said",
                "model_quoted", "values_found_in_report", "report_excerpt",
                "machine_class", "shares_term", "your_verdict_agree_or_class", "your_note",
            ])
            for i, a in enumerate(picked, 1):
                text = text_by_barcode[a.barcode]
                w.writerow([
                    i, a.barcode, a.field, a.gold, a.predicted,
                    a.evidence, a.stated_values,
                    # Trimmed: the whole report does not fit a spreadsheet cell
                    # and the diagnosis section is what the verdict turns on.
                    text[:1500],
                    a.mechanical_class, a.shares_term_with_gold, "", "",
                ])
        print(f"\nvalidation sample: {len(picked)} cases -> {val_path}")
        print("  fill 'your_verdict_agree_or_class' with 'agree' or the correct class")

    print(f"\nfull audit: {csv_path}")


if __name__ == "__main__":
    main()
