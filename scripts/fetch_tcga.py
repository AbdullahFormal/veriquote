"""Download and extract TCGA-Reports (Kefeli & Tatonetti, Patterns 2024).

Public, CC BY 4.0, via Mendeley Data DOI 10.17632/hyg5xkznpx.1
Only TCGA_Reports.csv.zip is fetched; the other dataset files are OCR
intermediates totalling ~8.7 GB and are not needed.
"""

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

FILE_ID = "60abe141-9352-4a54-943c-3d015eabefea"
URL = f"https://data.mendeley.com/public-files/datasets/hyg5xkznpx/files/{FILE_ID}/file_downloaded"
SHA256 = "bbbc0ee0c75d8feb0bb246b4fa40e8e29bba9775d4a9e4f41e0b73a7955e1c12"

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
ARCHIVE = RAW / "TCGA_Reports.csv.zip"


def _download(url: str, dest: Path) -> None:
    # Mendeley returns 403 to urllib's default user-agent.
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r, dest.open("wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 16):
            f.write(chunk)
            done += len(chunk)
            if total:
                sys.stdout.write(f"\r  {done * 100.0 / total:5.1f}%")
                sys.stdout.flush()
    print()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)

    if not ARCHIVE.exists():
        print(f"downloading -> {ARCHIVE}")
        _download(URL, ARCHIVE)
    else:
        print(f"already present: {ARCHIVE}")

    digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"checksum mismatch\n  expected {SHA256}\n  got      {digest}")
    print("checksum ok")

    with zipfile.ZipFile(ARCHIVE) as z:
        names = z.namelist()
        print("archive contains:", names)
        z.extractall(RAW)
    print(f"extracted into {RAW}")


if __name__ == "__main__":
    main()
