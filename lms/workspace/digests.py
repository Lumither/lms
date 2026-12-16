"""Content digests of large files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from lms.workspace.files import publish_text
from lms.workspace.paths import BUILD

MEMO = BUILD / "digests.json"


def _entry(path: Path) -> str:
    stat = path.stat()
    return f"{path}|{stat.st_size}|{stat.st_mtime_ns}"


def _memo() -> dict[str, str]:
    try:
        return json.loads(MEMO.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def known_digest(path: Path) -> str | None:
    """The digest file_digest found earlier for this path, size and modification time. Reads and writes nothing else."""
    return _memo().get(_entry(Path(path).resolve()))


def file_digest(path: Path) -> str:
    """SHA-256 of a file.
    Remembered by path, size and modification time, since recordings are large."""
    path = Path(path).resolve()
    entry = _entry(path)
    memo = _memo()
    if entry in memo:
        return memo[entry]
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    # A memo only: a lost race between two processes costs a re-hash, never a wrong hash.
    memo = {k: v for k, v in memo.items() if Path(k.split("|")[0]).exists()} | {entry: digest}
    publish_text(MEMO, json.dumps(memo, indent=0, ensure_ascii=False))
    return digest
