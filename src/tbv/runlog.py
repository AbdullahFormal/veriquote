"""Run provenance.

Every experiment writes a manifest beside its results. A number in the paper
should be traceable to the exact code, model build, prompt and seed that
produced it, and a replay that disagrees should be attributable rather than
mysterious.

Layout per run:

    runs/<run_id>/
        manifest.json    config, git SHA, model build, environment, timing
        records.jsonl    one JSON object per extraction, written as it happens

Results stream to JSONL rather than accumulating in memory, so a run killed
part-way keeps everything it had already produced.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _git_dirty() -> bool | None:
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT,
            capture_output=True, text=True, timeout=10,
        )
        return bool(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass
class Run:
    name: str
    config: dict[str, Any] = field(default_factory=dict)
    run_id: str = field(default="")
    _started: float = field(default=0.0, repr=False)

    flush_every: int = 5

    def __post_init__(self) -> None:
        if not self.run_id:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            self.run_id = f"{stamp}-{self.name}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._started = time.time()
        records = self.dir / "records.jsonl"
        # Count what a previous attempt left behind so a resumed run reports a
        # cumulative total rather than restarting its progress at zero.
        self._n = sum(1 for _ in records.open(encoding="utf-8")) if records.exists() else 0
        # A process killed mid-write leaves a partial final line with no
        # newline. Appending straight onto it would fuse that fragment with the
        # first resumed record and destroy both, so terminate it first and let
        # readers skip the orphan.
        if records.exists() and records.stat().st_size:
            with records.open("rb") as fh:
                fh.seek(-1, 2)
                needs_newline = fh.read(1) != b"\n"
            if needs_newline:
                with records.open("a", encoding="utf-8") as fh:
                    fh.write("\n")
        self._fh = records.open("a", encoding="utf-8")
        self._lock = threading.Lock()
        self._write_manifest(status="running")

    @property
    def dir(self) -> Path:
        return RUNS / self.run_id

    def _write_manifest(self, status: str, **extra: Any) -> None:
        manifest = {
            "run_id": self.run_id,
            "name": self.name,
            "status": status,
            "started_utc": datetime.fromtimestamp(self._started, timezone.utc).isoformat(),
            "elapsed_s": round(time.time() - self._started, 1),
            "n_records": self._n,
            "config": self.config,
            "git": {"sha": _git_sha(), "dirty": _git_dirty()},
            "env": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
            },
            **extra,
        }
        (self.dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8"
        )

    def log(self, record: Any) -> None:
        obj = asdict(record) if is_dataclass(record) else record
        # Serialised because extraction runs concurrently: two threads writing
        # to the same handle would interleave partial lines and corrupt both.
        with self._lock:
            self._fh.write(json.dumps(obj, default=str) + "\n")
            self._n += 1
            self._maybe_flush()

    def _maybe_flush(self) -> None:
        # Flush periodically: a crash mid-run should cost seconds of work, not
        # the whole run, and progress must be visible to a tail -f. Every 5
        # rather than every 25 -- at ~20s per extraction, 25 records is seven
        # minutes during which a run looks frozen.
        if self._n % self.flush_every == 0:
            self._fh.flush()
            self._write_manifest(status="running")

    def finish(self, status: str = "complete", **extra: Any) -> None:
        """Idempotent: callers record summary metrics explicitly, and the
        context manager then closes again on the way out."""
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()
        self._summary = {**getattr(self, "_summary", {}), **extra}
        self._write_manifest(status=status, **self._summary)

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type:
            self.finish("failed", error=repr(exc))
        elif not self._fh.closed:
            self.finish("complete")


def _pid_alive(pid: int) -> bool:
    """Windows has no os.kill(pid, 0); ask the task list instead."""
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                             capture_output=True, text=True, timeout=15)
        return str(pid) in out.stdout
    except (OSError, subprocess.SubprocessError):
        return False  # cannot tell -> treat as stale rather than block forever


class RunLock:
    """Stops two processes working the same run at once.

    A crashed session can leave an orphan still running. Starting a replacement
    then has both appending to the same records file: the barcodes stay unique
    because resume skips what is already there, but each process reads the file
    once at startup, so everything produced after that point is duplicated
    effort. That cost roughly 920 redundant model calls before this existed.

    Reclaims the lock when its holder is gone, so a crash cannot leave a run
    permanently unstartable.
    """

    def __init__(self, name: str):
        self.path = RUNS / "_locks" / f"{name}.lock"

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                holder = int(self.path.read_text().strip())
            except (ValueError, OSError):
                holder = None
            if holder and holder != os.getpid() and _pid_alive(holder):
                raise SystemExit(
                    f"pid {holder} is already working on {self.path.stem}. "
                    f"Wait for it, or kill it and rerun."
                )
            self.path.unlink(missing_ok=True)
        self.path.write_text(str(os.getpid()))
        return self

    def __exit__(self, *exc) -> None:
        try:
            if self.path.exists() and self.path.read_text().strip() == str(os.getpid()):
                self.path.unlink(missing_ok=True)
        except OSError:
            pass


def load_records(run_id: str, rescore: bool = True) -> list[dict]:
    """Records of a run, with correctness recomputed by the current scorer.

    Run files keep the label their run was scored with at the time; analyses
    should not depend on which scorer version that was. With `rescore` (the
    default) `exact_match`, and `is_error` where present, are recomputed from
    predicted/gold with `scoring.match`, so every analysis shares one set of
    labels. The stored values are kept as `exact_match_stored`."""
    path = RUNS / run_id / "records.jsonl"
    with path.open(encoding="utf-8") as fh:
        recs = [json.loads(line) for line in fh if line.strip()]
    if rescore:
        from tbv import scoring  # local import: runlog must not depend on scoring at import time
        for r in recs:
            if "predicted" in r and "gold" in r and "field" in r:
                ok = bool(scoring.match(r["predicted"], r["gold"], r["field"]))
                r["exact_match_stored"] = r.get("exact_match")
                r["exact_match"] = ok
                if "is_error" in r:
                    r["is_error"] = not ok
    return recs


def find_resumable(name: str, config: dict, match_keys: tuple[str, ...]) -> str | None:
    """The most recent run of `name` whose config agrees on `match_keys`.

    Resuming across a changed configuration would silently mix results from two
    different experiments, so the keys that define the experiment are compared
    rather than the whole config (which carries timings and fingerprints that
    legitimately differ between sessions).
    """
    for m in list_runs():
        if m.get("name") != name:
            continue
        prior = m.get("config") or {}
        if all(prior.get(k) == config.get(k) for k in match_keys):
            return m["run_id"]
    return None


def completed_keys(run_id: str, key: str = "barcode") -> set:
    """Identifiers already written, so a resumed run can skip them.

    Reads the JSONL directly rather than trusting the manifest count, which
    only refreshes periodically and undercounts after an abrupt stop.
    """
    path = RUNS / run_id / "records.jsonl"
    if not path.exists():
        return set()
    done = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)[key])
            except (json.JSONDecodeError, KeyError):
                # A run killed mid-write can leave a truncated final line.
                continue
    return done


_SECONDARY = ("prad-", "tcga_multi-", "-dense", "-hybrid")


def is_secondary(path_or_name: str) -> bool:
    """Runs outside the headline TCGA cohort: the second dataset, the excluded
    multi-diagnosis cases, and retrieval variants. Scripts that find runs by
    globbing directory names must skip these, or they would be mixed into the
    headline cells."""
    import re
    b = os.path.basename(str(path_or_name).rstrip("/\\"))
    return any(t in b for t in _SECONDARY) or bool(re.search(r"-k\d+$", b))


def list_runs() -> list[dict]:
    out = []
    for d in sorted(RUNS.glob("*/"), reverse=True):
        m = d / "manifest.json"
        if m.exists():
            out.append(json.loads(m.read_text(encoding="utf-8")))
    return out
