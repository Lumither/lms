"""Files that appear under their name only when complete."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def pending(path: Path) -> Iterator[Path]:
    """A temporary path beside `path`, with the same suffix, that takes its name when the block ends without an error.

    Processes writing the same file do not disturb each other, and a failure leaves an earlier file as it was."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.partial{path.suffix}")
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def publish_text(path: Path, text: str) -> None:
    with pending(path) as temporary:
        temporary.write_text(text, encoding="utf-8")
