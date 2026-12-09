"""Apply the checkers to a completed extraction run (RQ3).

    python scripts/run_checkers.py --run 20260929-143329-t-cite-qwen3_8b

Reads that run's records, scores each extraction with every checker, and writes
a new run containing one row per extraction with all checker scores side by
side. Keeping this separate from extraction means checkers can be re-run,
added, or swapped without paying for inference again -- which matters because
MedNLI arrives later than everything else.

The span checker already ran inline during extraction; its score is carried
through rather than recomputed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbv import backend, runlog  # noqa: E402
from tbv.checkers import judge, nli  # noqa: E402


def _pid_alive(pid: int) -> bool:
    """Windows has no os.kill(pid, 0); ask the task list instead."""
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                             capture_output=True, text=True, timeout=15)
        return str(pid) in out.stdout
    except (OSError, subprocess.SubprocessError):
        return False  # cannot tell -> assume stale rather than block forever


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="extraction run_id under runs/")
    p.add_argument("--nli-model", default=nli.GENERAL_NLI)
    p.add_argument("--medical-nli-model", default=nli.MEDICAL_NLI)
    p.add_argument("--judge-model", default="", help="empty to skip the judge")
    p.add_argument("--judge-think", choices=["on", "off"], default="off",
                   help="test-time reasoning for the judge; off by default, since it "
                        "tripled latency without changing verdicts in spot checks")
    p.add_argument("--judge-workers", type=int, default=2,
                   help="concurrent judge calls")
    p.add_argument("--judge-ctx", type=int, default=2048,
                   help="context window for the judge. Its prompt is a claim plus a "
                        "quote, a few hundred tokens, so the 8192 used for extraction "
                        "buys nothing and costs a KV cache per concurrent worker, "
                        "which is what exhausts an 8 GB card")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--judge-only", action="store_true",
                   help="fill the judge cache and exit without loading NLI. "
                        "PyTorch does not reliably hand VRAM back inside a live "
                        "process, so on an 8 GB card the only dependable way to "
                        "give Ollama its 6.2 GB is to run the judge in a process "
                        "that never loaded torch at all.")
    args = p.parse_args()

    records = runlog.load_records(args.run)
    if args.limit:
        records = records[: args.limit]
    source = runlog.list_runs()
    source_manifest = next((m for m in source if m["run_id"] == args.run), {})

    field = records[0]["field"] if records else None
    scorable = [r for r in records if r.get("evidence") and r.get("predicted")]
    print(f"{len(records)} records, {len(scorable)} with evidence to score")

    # NLI is batched: per-pair calls leave most of the GPU idle, and this runs
    # over thousands of pairs.
    pairs = [
        (r["evidence"], nli.hypothesis(r["field"], r["predicted"]))
        for r in scorable
    ]

    t0 = time.time()
    if args.judge_only:
        general, t_general = [], 0.0
    else:
        general = nli.check_batch(pairs, args.nli_model, args.batch_size) if pairs else []
        t_general = time.time() - t0

    if args.judge_only:
        medical, t_medical = [], 0.0
    elif args.medical_nli_model != args.nli_model:
        t0 = time.time()
        medical = nli.check_batch(pairs, args.medical_nli_model, args.batch_size)
        t_medical = time.time() - t0
    else:
        # Same checkpoint: reuse rather than pay twice. RQ3's comparison only
        # becomes meaningful once a MedNLI-tuned model is available (D4).
        medical, t_medical = general, 0.0

    # Deliberately not created when every judgement is already cached: the
    # assembly phase should need no model server at all, so it can run with
    # Ollama stopped and the whole machine's memory available to torch.
    judge_model = (
        backend.Ollama(args.judge_model, think=args.judge_think == "on",
                       num_ctx=args.judge_ctx)
        if args.judge_model and backend.available() else None
    )

    config = {
        "source_run": args.run,
        "source_config": source_manifest.get("config"),
        "field": field,
        "nli_model": args.nli_model,
        "medical_nli_model": args.medical_nli_model,
        "medical_is_placeholder": (args.medical_nli_model == args.nli_model
                                   or nli.MEDICAL_IS_PLACEHOLDER),
        "judge_model": args.judge_model or None,
        "judge_think": args.judge_think if args.judge_model else None,
        "nli_fingerprint": (nli.fingerprint(args.nli_model)
                            if pairs and not args.judge_only else None),
        "judge_fingerprint": judge_model.fingerprint() if judge_model else None,
        "judge_workers": args.judge_workers if args.judge_model else None,
        "judge_ctx": args.judge_ctx if args.judge_model else None,
        "nli_seconds_general": round(t_general, 1),
        "nli_seconds_medical": round(t_medical, 1),
    }

    # The judge is the only checker that costs a model call per record, so it is
    # run concurrently and up front, the way NLI is batched. Sequentially it
    # dominates the whole pass.
    judgements: dict[str, object] = {}
    if args.judge_model:
        # Judge results stream to a sidecar as they are produced and are read
        # back on a later attempt. The judge is the expensive part of this pass,
        # and an Ollama crash part-way through should cost the records still
        # outstanding, not every one already paid for.
        cache_path = (runlog.RUNS / "_judge_cache" /
                      f"{args.run}--{args.judge_model.replace(':', '_')}"
                      f"--think_{args.judge_think}.jsonl")
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        # Refuse to run if another process is already judging this source.
        # A crashed session can leave an orphan still working; starting a second
        # job then has both appending to the same cache, which wasted ~920 judge
        # calls before this guard existed. Correctness survived, since loading
        # the cache dedupes by barcode, but the compute did not.
        lock_path = cache_path.with_suffix(".lock")
        if lock_path.exists():
            try:
                holder = int(lock_path.read_text().strip())
            except (ValueError, OSError):
                holder = None
            if holder and _pid_alive(holder):
                raise SystemExit(
                    f"another judge process (pid {holder}) is already working on "
                    f"{args.run}. Wait for it, or kill it and rerun."
                )
            lock_path.unlink(missing_ok=True)  # stale
        lock_path.write_text(str(os.getpid()))

        cached: dict[str, dict] = {}
        if cache_path.exists():
            for line in cache_path.open(encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    cached[obj["barcode"]] = obj
                except json.JSONDecodeError:
                    continue  # truncated final line from a killed process
            print(f"  judge cache: {len(cached)} already scored")

        outstanding = [r for r in scorable if r["barcode"] not in cached]

        if outstanding and judge_model is None:
            lock_path.unlink(missing_ok=True)
            raise SystemExit(
                f"{len(outstanding)} records still need judging but Ollama is not "
                f"reachable. Start it and rerun with --judge-only, or rerun this "
                f"once every judgement is cached."
            )

        # Belt and braces: release even where nothing should have been loaded,
        # so the invariant is stated rather than assumed.
        if outstanding:
            nli.release()
        clients = [
            backend.Ollama(args.judge_model, think=args.judge_think == "on",
                           num_ctx=args.judge_ctx)
            for _ in range(args.judge_workers)
        ] if outstanding else []

        done = [0]
        t_judge = time.time()
        cache_lock = threading.Lock()
        cache_fh = cache_path.open("a", encoding="utf-8")

        def run_judge(pair):
            i, r = pair
            res = judge.check(r["evidence"], r["field"], r["predicted"],
                              clients[i % args.judge_workers])
            with cache_lock:
                cache_fh.write(json.dumps({
                    "barcode": r["barcode"], "verdict": res.verdict,
                    "score": res.score, "reason": res.reason,
                    "latency_s": res.latency_s,
                }) + "\n")
                done[0] += 1
                if done[0] % 10 == 0 or done[0] == len(outstanding):
                    cache_fh.flush()
                    el = time.time() - t_judge
                    print(f"\r  judge {done[0]}/{len(outstanding)}  elapsed {el / 60:.1f}m  "
                          f"eta {el / done[0] * (len(outstanding) - done[0]) / 60:.1f}m",
                          end="", flush=True)
            return r["barcode"], res

        try:
            if outstanding:
                with ThreadPoolExecutor(max_workers=args.judge_workers) as pool:
                    for bc, res in pool.map(run_judge, enumerate(outstanding)):
                        judgements[bc] = res
                print()
        finally:
            cache_fh.close()
            lock_path.unlink(missing_ok=True)

        for bc, obj in cached.items():
            judgements[bc] = judge.JudgeResult(
                obj["verdict"], obj["score"], obj.get("reason", ""),
                obj.get("latency_s", 0.0),
            )

    if args.judge_only:
        print(f"judge cache filled for {args.run}; rerun without --judge-only "
              f"to score NLI and assemble")
        return

    by_index = {id(r): i for i, r in enumerate(scorable)}
    with runlog.Run(f"checkers-{args.run}", config) as run:
        for r in records:
            i = by_index.get(id(r))
            g = general[i] if i is not None and i < len(general) else None
            m = medical[i] if i is not None and i < len(medical) else None
            j = judgements.get(r["barcode"])

            run.log({
                **{k: r[k] for k in (
                    "barcode", "project_id", "tss", "split", "field", "condition",
                    "model", "gold", "predicted", "exact_match", "abstained",
                    "evidence", "span_score", "span_exact", "ocr_cer",
                    "evidence_chars", "retrieved_chunks", "latency_s",
                ) if k in r},
                # Ground truth for RQ3: the checker should flag exactly these.
                "is_error": not r.get("exact_match", False),
                "nli_general": g.entailment if g else None,
                "nli_general_contradiction": g.contradiction if g else None,
                "nli_medical": m.entailment if m else None,
                "judge_score": j.score if j else None,
                "judge_verdict": j.verdict if j else None,
                "judge_reason": j.reason if j else None,
                "judge_latency_s": j.latency_s if j else None,
                "evidence_len": r.get("evidence_chars"),
                "retrieval_rank": (r["retrieved_chunks"][0]
                                   if r.get("retrieved_chunks") else None),
            })

        n_err = sum(not r.get("exact_match", False) for r in records)
        run.finish("complete", n_errors=n_err,
                   error_rate=round(n_err / max(1, len(records)), 4))
        print(f"\nrun: {run.dir}")
        print(f"errors to detect: {n_err}/{len(records)} ({n_err / max(1, len(records)):.1%})")


if __name__ == "__main__":
    main()
