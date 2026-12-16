"""Camera shots and bookmarks, and the notes a person saves about a clip.

Positions are world metres on the stage: x to the right of the default view, y away from it, z up.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

from lms.workspace.files import publish_text
from lms.workspace.paths import CACHE

FULL_HEIGHT = 2.125
CLOSE_HEIGHT = 0.7


class View(StrEnum):
    """Directions on the stage. LEFT shows the character's left side while she faces FRONT."""

    FRONT = "front"
    LEFT = "left"
    RIGHT = "right"
    BACK = "back"


# Camera rotation in degrees, XYZ Euler.
ROTATIONS = {View.FRONT: (90.0, 0.0, 0.0), View.LEFT: (90.0, 0.0, 90.0), View.RIGHT: (90.0, 0.0, -90.0), View.BACK: (90.0, 0.0, 180.0)}


@dataclass(frozen=True)
class Camera:
    """An orthographic shot: what F12 renders, and what the viewport shows through the camera.

    `height` is the visible height in metres. It takes the place of a distance, which changes nothing in this projection."""

    bone: str | None = None  # PMX name of the bone whose head stays in place in the picture; None stands still
    rotation: tuple[float, float, float] = ROTATIONS[View.FRONT]
    height: float = FULL_HEIGHT
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)  # centre of the picture: from the bone, or from the stage origin

    def __post_init__(self) -> None:
        if not self.height > 0:
            raise ValueError(f"A shot needs a positive height, not {self.height}")

    @classmethod
    def track(cls, bone: str, view: View = View.FRONT, height: float = CLOSE_HEIGHT,
              offset: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Camera:
        """Follow a bone, such as assets.YYBBone.LEFT_THIGH or any PMX name. The view keeps its direction while the character turns.
        An unknown bone is reported when the scene opens."""
        return cls(str(bone), ROTATIONS[View(view)], height, offset)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Camera:
        return cls(data["bone"], tuple(data["rotation"]), data["height"], tuple(data["offset"]))


# The full shot of the Luminous still, read once from the "Full" camera of M12-Still.glb.
DEFAULT_SHOT = Camera(offset=(0.0658333, 0.0, 0.8425))
# The same shot looking 12 degrees down, so that a floor is visible. It turns about a point 0.9 m above the stage.
GROUND_SHOT = Camera(rotation=(78.0, 0.0, 0.0), offset=(0.0658333, -0.0119549, 0.8437565))


@dataclass(frozen=True)
class Bookmark:
    """A frame worth returning to. The label is an observation to check, not a verdict about every run."""

    frame: int
    label: str
    shot: Camera | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Bookmark:
        shot = data.get("shot")
        return cls(data["frame"], data["label"], Camera.from_dict(shot) if shot else None)


@dataclass(frozen=True)
class Notes:
    """What a person saved about a clip: bookmarks and one shot."""

    bookmarks: tuple[Bookmark, ...] = ()
    shot: Camera | None = None


def notes_path(character: str, motion: str) -> Path:
    return CACHE / "notes" / character / f"{motion}.json"


def read_notes(path: Path) -> Notes:
    """Empty if nothing was saved. Raises ValueError for a damaged file, which is never overwritten."""
    if not path.exists():
        return Notes()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        shot = data.get("shot")
        return Notes(tuple(map(Bookmark.from_dict, data["bookmarks"])), Camera.from_dict(shot) if shot else None)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path} is damaged: {error!r}") from None


def write_notes(path: Path, notes: Notes) -> None:
    ordered = replace(notes, bookmarks=tuple(sorted(notes.bookmarks, key=lambda b: (b.frame, b.label))))
    publish_text(path, json.dumps(asdict(ordered), indent=1, ensure_ascii=False))
