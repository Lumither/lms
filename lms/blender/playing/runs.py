"""Finished runs in memory, complete and checked, so that playing and drawing never read a file."""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from lms.frames import Frames
from lms.physics import Physics
from lms.physics.parameters import from_stored

Array = npt.NDArray[Any]
GARMENT = ("x", "origin", "tri", "embed_tri", "embed_bary", "embed_offset", "render_tri", "render_material", "render_source",
           "render_corner_bary", "materials", "mask_vertices", "world")


@dataclass(frozen=True)
class RunData:
    """One run's arrays. Frame arrays are ordered like `frames`."""

    path: Path
    frames: Frames  # simulated, warm-up included
    bones: tuple[str, ...]
    groups: tuple[str, ...]  # "hair", "tie", "skirt" or "panel", per bone
    rotation: Array  # [frame, bone, 4] local quaternions
    location: Array  # [frame, bone, 3]
    physics: Physics
    guides: Array | None  # [frame, particle, 3] armature space
    guide_edges: Array | None
    colliders: list[dict[str, Any]]
    garment: dict[str, Any] | None  # garment_ arrays, None if the skirt is made of bones
    provenance: dict[str, Any] = field(repr=False)

    @property
    def name(self) -> str:
        return self.path.stem

    def position(self, frame: int) -> int | None:
        """Place of a frame in the arrays, None outside the run."""
        return frame - self.frames.first if self.frames.first <= frame <= self.frames.last else None

    @property
    def unverified(self) -> str:
        """What an older run cannot prove about itself; empty for a run that names its inputs."""
        return "" if self.provenance.get("record", {}).get("inputs") else "does not name the motion it was simulated from"


_loaded: dict[str, RunData] = {}


def loaded(path: str | Path) -> RunData | None:
    """A run already in memory. Reads nothing."""
    return _loaded.get(str(path))


def load(path: Path) -> RunData:
    """Read a run, or return it from memory.
    Raises ValueError if the file is missing, damaged or incomplete."""
    path = path.resolve()
    if str(path) not in _loaded:
        try:
            _loaded[str(path)] = _read(path)
        except (OSError, KeyError, EOFError, zipfile.BadZipFile, json.JSONDecodeError) as error:
            raise ValueError(f"{path.name} is not a complete run: {error}") from None
    return _loaded[str(path)]


def keep_only(paths: set[str]) -> None:
    """Free the memory of every other run."""
    for path in set(_loaded) - paths:
        del _loaded[path]


def _read(path: Path) -> RunData:
    with np.load(path) as archive:
        arrays = {name: archive[name] for name in archive.files}
    frames = arrays["frames"]
    if not len(frames) or not np.array_equal(frames, np.arange(frames[0], frames[0] + len(frames))):
        raise ValueError(f"{path.name} skips frames")
    rotation, location, bones = arrays["q"], arrays["loc"], arrays["bones"]
    if rotation.shape != (len(frames), len(bones), 4) or location.shape != (len(frames), len(bones), 3):
        raise ValueError(f"{path.name} does not hold every bone on every frame")
    if not (np.isfinite(rotation).all() and np.isfinite(location).all()):
        raise ValueError(f"{path.name} holds values that are not numbers")
    garment = None
    if "garment_x" in arrays:
        garment = {f"garment_{name}": arrays[f"garment_{name}"] for name in GARMENT}
        if len(garment["garment_x"]) != len(frames) or len(garment["garment_origin"]) != len(frames):
            raise ValueError(f"{path.name} does not hold the garment on every frame")
    return RunData(
        path, Frames(int(frames[0]), int(frames[-1])), tuple(map(str, bones)), tuple(map(str, arrays["groups"])), rotation, location,
        from_stored(json.loads(str(arrays["params"]))), arrays.get("guides"), arrays.get("guide_edges"),
        json.loads(str(arrays["colliders"])) if "colliders" in arrays else [], garment,
        json.loads(str(arrays["provenance"])) if "provenance" in arrays else {})
