"""What the download scripts share: where downloads are stored, and checked downloads."""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER = "https://web.informatik.uni-mannheim.de/pi1"  # of LibKGE's authors


def data_dir(option: Path | None) -> Path:
    """Where downloads are stored: --dir, else $CP4KGE_HOME, else data/ of the repository."""
    return option or Path(os.environ.get("CP4KGE_HOME") or ROOT / "data")


def megabytes(size: int) -> str:
    digits = 2 if size < 1e6 else 1 if size < 1e7 else 0
    return f"{size / 1e6:.{digits}f} MB"


def fetch(url: str, target: Path, sha256: str, size: int) -> None:
    """Downloads `url` to `target`, which gets its name once its SHA-256 is checked: a
    file that is there is complete."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{target.name}.part")
    digest, done = hashlib.sha256(), 0
    progress = sys.stderr.isatty()  # a line that is rewritten: not in the log of a batch job
    with urllib.request.urlopen(url) as response, open(part, "wb") as file:
        while chunk := response.read(1 << 20):
            file.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if progress:
                print(f"\r  {done / size:4.0%} of {megabytes(size)}", end="", file=sys.stderr)
    if progress:
        print("\r" + " " * 30 + "\r", end="", file=sys.stderr)
    if digest.hexdigest() != sha256:
        part.unlink()
        raise SystemExit(f"{url}: its SHA-256 is {digest.hexdigest()}, not {sha256}")
    part.replace(target)


def download(entry, home: Path) -> None:
    """Downloads a dataset or a model into `home`, unless it is there."""
    kind, path = entry.kind, entry.path(home)
    if path.exists():
        print(f"{kind} {entry.name}: already in {path}")
        return
    print(f"{kind} {entry.name}: downloading {megabytes(entry.size)} from {entry.url}")
    entry.download(home)
    print(f"{kind} {entry.name}: in {path}")
