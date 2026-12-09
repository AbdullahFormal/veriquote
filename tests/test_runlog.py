import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbv import runlog


@pytest.fixture
def tmp_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "RUNS", tmp_path)
    return tmp_path


class TestResume:
    def test_records_survive_a_reopen(self, tmp_runs):
        with runlog.Run("x", {"a": 1}, run_id="r1") as r:
            for i in range(4):
                r.log({"barcode": f"B{i}"})
        with runlog.Run("x", {"a": 1}, run_id="r1") as r:
            r.log({"barcode": "B4"})
        assert [x["barcode"] for x in runlog.load_records("r1")] == [f"B{i}" for i in range(5)]

    def test_truncated_final_line_does_not_destroy_the_next_record(self, tmp_runs):
        """A killed process leaves a partial line with no newline. Appending
        onto it would fuse the fragment with the first resumed record."""
        with runlog.Run("x", {}, run_id="r2") as r:
            for i in range(3):
                r.log({"barcode": f"B{i}"})
        path = tmp_runs / "r2" / "records.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write('{"barcode":"TRUNC')          # no newline, as a kill leaves it

        with runlog.Run("x", {}, run_id="r2") as r:
            r.log({"barcode": "B3"})

        good, orphans = [], 0
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                good.append(json.loads(line)["barcode"])
            except json.JSONDecodeError:
                orphans += 1
        assert good == ["B0", "B1", "B2", "B3"]
        assert orphans == 1

    def test_completed_keys_skips_unparseable_lines(self, tmp_runs):
        with runlog.Run("x", {}, run_id="r3") as r:
            r.log({"barcode": "A"})
            r.log({"barcode": "B"})
        (tmp_runs / "r3" / "records.jsonl").open("a", encoding="utf-8").write("{bad\n")
        assert runlog.completed_keys("r3") == {"A", "B"}

    def test_find_resumable_requires_matching_config(self, tmp_runs):
        cfg = {"field": "t", "condition": "cite", "seed": 0}
        with runlog.Run("job", cfg, run_id="r4"):
            pass
        assert runlog.find_resumable("job", cfg, ("field", "condition", "seed")) == "r4"
        # A different seed is a different experiment and must not be resumed.
        other = {**cfg, "seed": 1}
        assert runlog.find_resumable("job", other, ("field", "condition", "seed")) is None

    def test_find_resumable_ignores_other_jobs(self, tmp_runs):
        with runlog.Run("job-a", {"field": "t"}, run_id="r5"):
            pass
        assert runlog.find_resumable("job-b", {"field": "t"}, ("field",)) is None

    def test_resumed_run_counts_cumulatively(self, tmp_runs):
        with runlog.Run("x", {}, run_id="r6") as r:
            for i in range(3):
                r.log({"barcode": f"B{i}"})
        r2 = runlog.Run("x", {}, run_id="r6")
        assert r2._n == 3
        r2.log({"barcode": "B3"})
        r2.finish()
        assert json.loads((tmp_runs / "r6" / "manifest.json").read_text())["n_records"] == 4


class TestManifest:
    def test_failure_is_recorded(self, tmp_runs):
        with pytest.raises(ValueError):
            with runlog.Run("x", {}, run_id="r7") as r:
                r.log({"barcode": "A"})
                raise ValueError("boom")
        m = json.loads((tmp_runs / "r7" / "manifest.json").read_text())
        assert m["status"] == "failed" and "boom" in m["error"]

    def test_summary_metrics_survive_the_context_exit(self, tmp_runs):
        with runlog.Run("x", {}, run_id="r8") as r:
            r.log({"barcode": "A"})
            r.finish("complete", exact_match=0.75)
        m = json.loads((tmp_runs / "r8" / "manifest.json").read_text())
        assert m["exact_match"] == 0.75 and m["status"] == "complete"


class TestJudgeOnlyIsolation:
    """--judge-only exists so the judge runs in a process that never loads
    torch: PyTorch does not hand VRAM back inside a live process, and on an
    8 GB card Ollama cannot fit beside it. A stray `import torch` anywhere on
    that path silently undoes the whole arrangement, which is how a defensive
    release() call once caused 'the paging file is too small'."""

    def test_release_does_not_import_torch(self):
        import subprocess
        import sys as _sys
        from pathlib import Path as _Path

        root = _Path(__file__).resolve().parents[1]
        code = (
            "import sys; sys.path.insert(0, r'%s');"
            "from tbv.checkers import nli, judge;"
            "from tbv import backend, runlog;"
            "nli.release();"
            "print('torch' in sys.modules)" % (root / "src")
        )
        out = subprocess.run([_sys.executable, "-c", code],
                             capture_output=True, text=True, timeout=120)
        assert out.stdout.strip().endswith("False"), out.stdout + out.stderr


class TestRunLock:
    def test_second_process_is_refused(self, tmp_runs, monkeypatch):
        import os
        with runlog.RunLock("cell-a"):
            path = tmp_runs / "_locks" / "cell-a.lock"
            assert path.exists() and path.read_text().strip() == str(os.getpid())

            # A different holder that is still alive. The liveness check is
            # patched rather than using a real pid: there is no portable
            # always-alive pid (pid 1 exists on Unix, not on Windows), and the
            # thing under test is the refusal, not the lookup.
            path.write_text("424242")
            monkeypatch.setattr(runlog, "_pid_alive", lambda pid: True)
            with pytest.raises(SystemExit):
                with runlog.RunLock("cell-a"):
                    pass
            monkeypatch.undo()
            path.write_text(str(os.getpid()))

    def test_stale_lock_is_reclaimed(self, tmp_runs):
        (tmp_runs / "_locks").mkdir(parents=True, exist_ok=True)
        (tmp_runs / "_locks" / "cell-b.lock").write_text("999999")
        with runlog.RunLock("cell-b"):
            pass  # must not raise
        assert not (tmp_runs / "_locks" / "cell-b.lock").exists()

    def test_lock_released_after_failure(self, tmp_runs):
        with pytest.raises(ValueError):
            with runlog.RunLock("cell-c"):
                raise ValueError("boom")
        assert not (tmp_runs / "_locks" / "cell-c.lock").exists()
