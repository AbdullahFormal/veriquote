"""Restore the prostatectomy quotes that the public release leaves out.

    python scripts/restore_prad_quotes.py           # rebuild the quotes in place
    python scripts/restore_prad_quotes.py --check   # verify only, change nothing

The prostatectomy reports (Grothey et al., Zenodo, doi:10.5281/zenodo.14175293,
CC BY 4.0) are not redistributed with this work. In the released per-record
outputs, every quote a model took from one of those reports is therefore stored
without its text, as

  evidence_segments   the quote as a list of pieces: [start, end] is a stretch
                      of the original report, a string is text the model wrote
                      itself (a changed space or letter, an inserted word)
  evidence_sha256     the first 16 hex digits of the quote's SHA-256

Put PRAD_reports_eng.xlsx and PRAD_ground_truth.xlsx from that record in
data/raw/prad_zenodo/ and run this script once before any prostatectomy
analysis. Each rebuilt quote is checked against its hash, so it is exactly the
text the model produced. The judge's free-text reasons for these records are
not released and are not needed by any table.

The same module supplies `encode`, which the release build uses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_REF = 4  # shorter stretches are kept as literal text


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def encode(quote: str, report: str) -> dict:
    """Split `quote` greedily into the longest stretches found in `report`
    (stored as offsets) and the characters in between (stored as text)."""
    segs: list = []
    lit = ""
    j, prev = 0, 0
    while j < len(quote):
        n = MIN_REF
        if quote[j:j + n] not in report or j + n > len(quote):
            lit += quote[j]
            j += 1
            continue
        while j + n < len(quote) and quote[j:j + n + 1] in report:
            n += 1
        piece = quote[j:j + n]
        k = report.find(piece, prev)
        if k < 0:
            k = report.find(piece)
        if lit:
            segs.append(lit)
            lit = ""
        segs.append([k, k + n])
        prev = k + n
        j += n
    if lit:
        segs.append(lit)
    out = {"evidence_segments": segs, "evidence_sha256": sha16(quote)}
    if decode(out, report) != quote:
        raise ValueError("encode/decode round trip failed")
    return out


def decode(rec: dict, report: str) -> str:
    return "".join(report[s[0]:s[1]] if isinstance(s, list) else s
                   for s in rec["evidence_segments"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify only")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from tbv.data import load_prad  # noqa: E402

    reports = load_prad().set_index("barcode")["text"].to_dict()
    files = sorted((ROOT / "runs").glob("*prad*/records.jsonl"))
    if not files:
        print("no prostatectomy runs found under runs/")
        return 1
    n_done = n_bad = 0
    for f in files:
        out = []
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("evidence_sha256") and r.get("evidence") is None:
                q = decode(r, reports[r["barcode"]])
                if sha16(q) != r["evidence_sha256"]:
                    n_bad += 1
                    print(f"hash mismatch: {f.parent.name} {r['barcode']}")
                else:
                    n_done += 1
                    if not args.check:
                        r["evidence"] = q
            out.append(json.dumps(r, ensure_ascii=False))
        if not args.check:
            f.write_text("\n".join(out) + "\n", encoding="utf-8")
    verb = "verified" if args.check else "restored"
    print(f"{verb} {n_done} quotes in {len(files)} files; {n_bad} mismatches")
    return 1 if n_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
