"""Run one extraction condition over a cohort sample.

    python scripts/run_extraction.py --field t --condition cite --model qwen3:8b --n 200

Every record is written to runs/<run_id>/records.jsonl as it is produced, with
the gold label alongside the prediction so nothing needs re-joining later. The
span checker runs inline because it is nearly free and its result is needed for
every downstream analysis.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbv import backend, chunking, data, prompts, retrieval, runlog, schema, scoring  # noqa: E402
from tbv.checkers import span  # noqa: E402


def normalize_answer(value: str | None) -> str:
    return (value or "").strip().lower().rstrip(".")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--field", required=True, choices=list(schema.FIELDS))
    p.add_argument("--condition", required=True, choices=list(prompts.CONDITIONS))
    p.add_argument("--model", default="mock")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--split", default="val", choices=["train", "val", "test", "all"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--chunk-target", type=int, default=700)
    p.add_argument("--workers", type=int, default=1,
                   help="concurrent requests; 2 nearly doubles throughput on 8GB, "
                        "4 adds almost nothing (F16)")
    p.add_argument("--think", choices=["on", "off"], default=None,
                   help="test-time reasoning on models that support it; "
                        "recorded as an experimental variable")
    p.add_argument("--dataset", default="tcga", choices=["tcga", "tcga_multi", "prad"],
                   help="tcga: single-diagnosis headline cohort; tcga_multi: the "
                        "excluded multi-diagnosis cases, labelled from the primary-"
                        "disease record; prad: prostatectomy reports with labels "
                        "taken from the text (second dataset)")
    p.add_argument("--retriever", default="bm25", choices=["bm25", "dense", "hybrid"],
                   help="retrieve_cite only")
    p.add_argument("--resume", action="store_true",
                   help="continue the most recent matching run instead of starting over")
    args = p.parse_args()

    if args.dataset == "prad":
        df = data.load_prad()
        cohort = df[df[schema.FIELDS[args.field].label_col].notna()].reset_index(drop=True)
        args.split = "all"
    elif args.dataset == "tcga_multi":
        cohort = data.cohort_multi(data.load_multi(), args.field)
        args.split = "all"
    else:
        df = data.load()
        cohort = data.cohort(df, args.field)
    if args.split != "all":
        from tbv import splits
        assignment = splits.institution_split(cohort, seed=args.seed)
        cohort = cohort[assignment == args.split]
    sample = cohort.sample(min(args.n, len(cohort)), random_state=args.seed)

    def make_client():
        if args.model == "mock":
            return backend.Mock()
        return backend.Ollama(
            args.model, seed=args.seed,
            think=None if args.think is None else args.think == "on",
        )

    model = make_client()
    if args.model != "mock" and not backend.available():
        raise SystemExit("Ollama is not reachable on localhost:11434. Start `ollama serve`.")

    json_schema = schema.json_schema(prompts.requires_evidence(args.condition))
    label_col = schema.FIELDS[args.field].label_col

    config = vars(args) | {
        "cohort_size": len(cohort),
        "sampled": len(sample),
        "model_fingerprint": model.fingerprint(),
        "json_schema": json_schema,
        "system_prompt": prompts.SYSTEM,
    }

    suffix = "" if args.think is None else f"-think_{args.think}"
    prefix = "" if args.dataset == "tcga" else f"{args.dataset}-"
    rsuffix = "" if args.retriever == "bm25" else f"-{args.retriever}"
    ksuffix = "" if args.top_k == 3 else f"-k{args.top_k}"
    run_name = (f"{prefix}{args.field}-{args.condition}-{args.model.replace(':', '_')}"
                f"{suffix}{rsuffix}{ksuffix}")
    resume_id, done = None, set()
    if args.resume:
        # Match on what defines the experiment. Resuming across a changed
        # sample or seed would silently merge two different experiments.
        resume_id = runlog.find_resumable(
            run_name, config,
            ("field", "condition", "model", "split", "seed", "n", "think",
             "dataset", "retriever", "top_k")
        )
        if resume_id:
            done = runlog.completed_keys(resume_id)
            print(f"resuming {resume_id}: {len(done)} already done")
        else:
            print("no matching run to resume; starting fresh")

    remaining = sample[~sample.barcode.isin(done)]
    if not len(remaining):
        print("nothing left to do")
        return

    n_correct = n_located = 0
    counter = itertools.count(1)
    # Guard against a second process working the same cell, which is how a
    # crashed session previously duplicated hundreds of model calls.
    lock = runlog.RunLock(run_name)
    progress_lock = threading.Lock()

    with lock, runlog.Run(run_name, config, run_id=resume_id or "") as run:

        def process(row, client) -> None:
            nonlocal n_correct, n_located

            if args.condition == prompts.RETRIEVE_CITE:
                chunks = chunking.split_report(row.text, target=args.chunk_target,
                                               limit=args.chunk_target * 2)
                if args.retriever == "bm25":
                    hits = retrieval.BM25Report(chunks).for_field(args.field, k=args.top_k)
                else:
                    from tbv import dense
                    hits = dense.search_field(chunks, args.field, k=args.top_k,
                                              hybrid=args.retriever == "hybrid")
                context = retrieval.assemble(hits)
                chunk_ids = [h.chunk.index for h in hits]
            else:
                context, chunk_ids = row.text, []

            system, user = prompts.build(args.field, context, args.condition)
            completion = client.generate(system, user, json_schema)

            obj = completion.parsed or {}
            value = obj.get("value")
            evidence = obj.get("evidence")

            # Evidence is always checked against the FULL report, never the
            # retrieved excerpt: a quote that exists only in the excerpt the
            # model was shown is still a quote from the report.
            sp = span.check(evidence, row.text) if evidence is not None else None
            cer = span.character_error_rate(evidence, row.text, sp) if sp and sp.located else None

            gold = row[label_col]
            # Field-aware, because "pT3" and "T3" are the same category and a
            # raw string comparison would report a correct answer as an error.
            correct = scoring.match(value, gold, args.field)
            with progress_lock:
                n_correct += correct
                n_located += bool(sp and sp.located)

            run.log({
                "barcode": row.barcode,
                "project_id": row.project_id,
                "tss": row.tss,
                "dataset": args.dataset,
                "split": args.split,
                "field": args.field,
                "condition": args.condition,
                "model": args.model,
                "gold": gold,
                "gold_coarse": row.get(f"{args.field}_coarse"),
                "predicted": value,
                "exact_match": bool(correct),
                "abstained": normalize_answer(value) == schema.NOT_STATED,
                "evidence": evidence,
                "span_score": sp.score if sp else None,
                "span_exact": sp.exact if sp else None,
                "span_start": sp.start if sp else None,
                "span_end": sp.end if sp else None,
                "evidence_chars": sp.length if sp else None,
                "ocr_cer": cer,
                "retrieved_chunks": chunk_ids,
                "report_chars": int(row.n_chars),
                "prompt_tokens": completion.prompt_eval_count,
                "output_tokens": completion.eval_count,
                "context_truncated": completion.truncated,
                "latency_s": completion.latency_s,
                "parse_failed": completion.parsed is None,
                "raw": None if completion.parsed else completion.text[:500],
            })

            i = next(counter)
            if i % 5 == 0 or i == len(remaining):
                print(f"\r  {len(done) + i}/{len(sample)}  acc={n_correct / i:.3f}  "
                      f"located={n_located / i:.3f}", end="", flush=True)

        rows = [r for _, r in remaining.iterrows()]
        if args.workers == 1:
            for row in rows:
                process(row, model)
        else:
            # One client per worker; the backend holds no shared mutable state,
            # and the run's own writes are serialised by its lock.
            clients = [make_client() for _ in range(args.workers)]
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(lambda p: process(p[1], clients[p[0] % args.workers]),
                              enumerate(rows)))

        print()
        run.finish("complete",
                   exact_match=round(n_correct / max(1, len(remaining)), 4),
                   evidence_located=round(n_located / max(1, len(remaining)), 4))
        print(f"\nrun: {run.dir}")


if __name__ == "__main__":
    main()
