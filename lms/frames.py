"""Inclusive frame ranges."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Frames:
    """Every animation frame from `first` to `last`, both included."""

    first: int
    last: int

    def __post_init__(self) -> None:
        if self.last < self.first:
            raise ValueError(f"Frames {self.first}-{self.last} are reversed")

    @classmethod
    def parse(cls, text: str) -> Frames:
        """`"4650-4850"` -> Frames(4650, 4850)."""
        first, dash, last = text.partition("-")
        if not (dash and first.isdecimal() and last.isdecimal()):
            raise ValueError(f"Expected FIRST-LAST, got {text!r}")
        return cls(int(first), int(last))

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.first, self.last + 1))

    def __len__(self) -> int:
        return self.last - self.first + 1

    def __str__(self) -> str:
        return f"{self.first}-{self.last}"

    def covers(self, other: Frames) -> bool:
        return self.first <= other.first and other.last <= self.last
