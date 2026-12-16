"""A finished simulation on disk."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lms.engine.format import COMPLETE_SINCE
from lms.frames import Frames
from lms.interop import npz
from lms.physics import Physics
from lms.physics.parameters import from_stored
from lms.workspace.digests import file_digest


@dataclass(frozen=True)
class Run:
    """One complete cache.
    Files are never rewritten, so a Run can be kept and passed around."""

    path: Path
    frames: Frames  # recorded frames, warm-up included
    physics: Physics  # the settings it was simulated with
    provenance: dict[str, Any] = field(repr=False)
    reused: bool = False  # True when bake() found it instead of simulating

    @classmethod
    def open(cls, path: str | Path, *, reused: bool = False) -> Run:
        """Open any cache, including ones from earlier versions (check `inputs_recorded`).
        Reads metadata only and needs no PyTorch; arrays are read by `tensors` and `garment_arrays`."""
        path = Path(path).resolve()
        stored = npz.read_plain(path, *({"frames", "params", "provenance"} & set(npz.names(path))))
        frames = stored["frames"]
        provenance = json.loads(stored.get("provenance", "{}"))
        recorded = Frames(frames[0], frames[-1])
        if len(frames) != len(recorded):
            raise ValueError(f"{path.name} has {len(frames)} of the {len(recorded)} frames in {recorded}")
        return cls(path, recorded, from_stored(json.loads(stored["params"])), provenance, reused)

    @property
    def inputs_recorded(self) -> bool:
        """Whether the cache names every input and source that produced it.
        False for caches written before identities covered the garment loop, field data and libraries:
        fine to play, not evidence about the current code."""
        return self.provenance.get("record", {}).get("schema", 0) >= COMPLETE_SINCE

    @property
    def surface(self) -> Path | None:
        """The character surface this run was simulated against, if that exact file is still here."""
        path, digest = self.provenance.get("surface"), self.provenance.get("record", {}).get("surface")
        if not path or not digest or not Path(path).exists() or file_digest(Path(path)) != digest:
            return None
        return Path(path)

    def garment_arrays(self) -> dict[str, Any] | None:
        """The simulated garment mesh (physics.cloth.mesh_garment.playback_arrays), None if this run has none."""
        names = [name for name in npz.names(self.path) if name.startswith("garment_")]
        return npz.read(self.path, *names) if "garment_x" in names else None

    def tensors(self, *names: str) -> dict[str, Any]:
        """Stored arrays by name, such as "guides" [frame, particle, 3] in armature space."""
        return npz.read(self.path, *names)

    def __str__(self) -> str:
        origin = "reused" if self.reused else "baked"
        return f"{self.path.stem} ({origin}, frames {self.frames})"
