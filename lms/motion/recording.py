"""The two local recordings every simulation of a clip reads."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Recording:
    """Files exported once from Blender; simulations never modify them.

    surface may be None only for settings that never touch the skinned body."""

    rig_motion: Path  # rest rig, PMX colliders and per-frame bone motion in armature space
    surface: Path | None  # character mesh, skin weights and per-frame skin matrices
