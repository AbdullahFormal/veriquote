"""Frontier-model upper bound via the Claude Code CLI (subscription, headless).

    python scripts/run_frontier.py --field t --n 200 --model sonnet

Uses exactly the prompts, JSON schema, scorer and span locator of the local
runs, on the first n of the same held-out reports the local models saw (taken
from the qwen3 `cite` run of that field, so the samples are identical).
Resumable: records already written are skipped. Stops with exit code 2 when the
CLI reports a usage/rate limit, so it can simply be re-run after the reset.

Reproducibility note: through the CLI, temperature and seed are not exposed;
the model ID actually used and the CLI version are recorded per record.
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tbv import prompts, schema, scoring  # noqa: E402
from tbv.checkers import span  # noqa: E402

SOURCE = {"t": "20260930-162905-t-cite-qwen3_8b-think_off",
          "grade": "20260930-171057-grade-cite-qwen3_8b-think_off",
          "histology": "20260930-175209-histology-cite-qwen3_8b-think_off"}
CLAUDE = os.environ.get("CLAUDE_BIN", "claude")
LIMIT_WORDS = ("usage limit", "rate limit", "limit reached", "too many requests", "overloaded", "429")


def cli_version() -> str:
    try:
        return subprocess.run([CLAUDE, "--version"], capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--field", required=True, choices=list(SOURCE))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--model", default="sonnet")
    args = p.parse_args()

    out_dir = ROOT / "runs" / f"frontier-{args.field}-cite-{args.model}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "records.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["barcode"] for l in out.open(encoding="utf-8")}

    src = [json.loads(l) for l in (ROOT / "runs" / SOURCE[args.field] / "records.jsonl").open(encoding="utf-8")]
    sample = src[: args.n]
    reports = pd.read_csv(ROOT / "data" / "raw" / "TCGA_Reports.csv")
    reports["barcode"] = reports.patient_filename.str.split(".").str[0]
    text = dict(zip(reports.barcode, reports.text))

    js = json.dumps(schema.json_schema(require_evidence=True))
    version = cli_version()
    (out_dir / "manifest.json").write_text(json.dumps({
        "run_id": out_dir.name, "name": out_dir.name, "field": args.field, "condition": "cite", "model_alias": args.model, "n": args.n,
        "source_run": SOURCE[args.field], "cli_version": version,
        "note": "Claude Code CLI headless (-p), tools disabled, no session persistence; "
                "temperature/seed not exposed"}, indent=2), encoding="utf-8")

    todo = [r for r in sample if r["barcode"] not in done]
    print(f"{args.field}: {len(done)} done, {len(todo)} to go", flush=True)
    for i, r in enumerate(todo, 1):
        report = text[r["barcode"]]
        system, user = prompts.build(args.field, report, prompts.CITE)
        t0 = time.time()
        proc = subprocess.run(
            [CLAUDE, "-p", "--tools", "", "--no-session-persistence", "--model", args.model,
             "--output-format", "json", "--system-prompt", system, "--json-schema", js],
            input=user, capture_output=True, text=True, encoding="utf-8", timeout=300)
        latency = time.time() - t0
        try:
            res = json.loads(proc.stdout)
        except json.JSONDecodeError:
            res = {"is_error": True, "result": (proc.stdout or proc.stderr)[:500]}
        blob = (str(res.get("result", "")) + proc.stderr).lower()
        if res.get("is_error") or "api error" in blob:
            if any(w in blob for w in LIMIT_WORDS):
                print(f"usage limit reached after {i - 1} new records; re-run later to resume", flush=True)
                sys.exit(2)
            # Any other API error (unsupported model, auth, outage) must not be
            # recorded as a model answer: stop without writing this record.
            print(f"API error after {i - 1} new records, nothing written for this one:\n"
                  f"{str(res.get('result'))[:400]}", flush=True)
            sys.exit(3)
        obj = res.get("structured_output") or {}
        value, evidence = obj.get("value"), obj.get("evidence")
        sp = span.check(evidence, report) if evidence else None
        models_used = [m for m in (res.get("modelUsage") or {}) if "haiku" not in m] or list(res.get("modelUsage") or {})
        rec = {
            "barcode": r["barcode"], "project_id": r["project_id"], "tss": r["tss"],
            "field": args.field, "condition": "cite", "model": f"claude-cli:{args.model}",
            "model_id": models_used[0] if models_used else None, "cli_version": version,
            "gold": r["gold"], "predicted": value,
            "exact_match": bool(scoring.match(value, r["gold"], args.field)),
            "abstained": scoring.normalize(value) == scoring.normalize(schema.NOT_STATED),
            "evidence": evidence, "span_score": sp.score if sp else None,
            "span_exact": sp.exact if sp else None, "latency_s": round(latency, 2),
            "parse_failed": not obj, "raw": None if obj else str(res.get("result"))[:500],
        }
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if i % 10 == 0:
            print(f"  {i}/{len(todo)}  last {latency:.1f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
