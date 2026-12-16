"""The request that opens an Eval window: plain data from experiments and the command line to Blender."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

from lms.assets import Character, Motion, from_json, to_json
from lms.evaluation.shots import Bookmark, Camera


class Renderer(StrEnum):
    LUMINOUS = "luminous"
    SOLID = "solid"  # Blender's textured solid view; needs nothing prepared beyond the scene


class Overlay(StrEnum):
    """Measurements drawn over a mesh-cloth run."""

    CROSSINGS = "crossings"  # edges where garment and thighs pass through each other
    STRAIN = "strain"  # change of length of every simulated edge


@dataclass(frozen=True)
class Request:
    """Everything one Eval window starts from.
    Written to a file of its own, so windows opened at the same time do not disturb each other."""

    scene: Path
    source: Literal["motion", "bullet", "keyed", "run"]
    character: Character
    motion: Motion
    review: str = "full"  # "full", "stored", a window named by the motion, or FIRST-LAST
    runs: tuple[Path, ...] = ()  # one run, or the ones for slots A and B; the first is shown
    renderer: Renderer = Renderer.LUMINOUS
    ground: bool = False
    frame: int | None = None  # open paused here; None plays the review range
    camera: Camera | None = None  # None is the default shot
    bookmarks: tuple[Bookmark, ...] = ()  # shown beside the saved ones, not saved
    overlays: tuple[Overlay, ...] = ()

    def __post_init__(self) -> None:
        if self.source not in ("motion", "bullet", "keyed", "run") or (self.source == "run") != bool(self.runs) or len(self.runs) > 2:
            raise ValueError(f"A {self.source!r} source with {len(self.runs)} runs makes no sense")
        if self.overlays and self.source != "run":
            raise ValueError("Overlays measure a simulated run; this source has none")

    def to_json(self) -> str:
        plain = dict(scene=str(self.scene), source=self.source, clip=to_json(self.character, self.motion), review=self.review,
                     runs=[str(run) for run in self.runs], renderer=self.renderer, ground=self.ground, frame=self.frame,
                     camera=asdict(self.camera) if self.camera else None, bookmarks=[asdict(b) for b in self.bookmarks], overlays=self.overlays)
        return json.dumps(plain, indent=1, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> Request:
        data = json.loads(text)
        character, motion = from_json(data["clip"])
        return cls(Path(data["scene"]), data["source"], character, motion, data["review"], tuple(map(Path, data["runs"])), Renderer(data["renderer"]),
                   data["ground"], data["frame"], Camera.from_dict(data["camera"]) if data["camera"] else None,
                   tuple(map(Bookmark.from_dict, data["bookmarks"])), tuple(map(Overlay, data["overlays"])))
