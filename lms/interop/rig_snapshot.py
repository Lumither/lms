"""The rig recording as it is written from a scene. motion.rig.load_rig_motion reads it."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


@dataclass
class RigSnapshot:
    """The armature in the bind pose, armature space. `world` places it in the scene."""

    names: list[str]
    name_j: list[str]  # Japanese PMX names
    parent: list[int]  # index into names, -1 at a root
    children: list[list[str]]
    head: Array  # [bone, 3]
    tail: Array  # [bone, 3]
    matrix: Array  # [bone, 4, 4]
    world: Array  # [4, 4]
    tie_width: list[float]  # half width at each tie bone
    radius: dict[str, float]  # of PMX rigid bodies, by bone
    bodies: dict[str, dict[str, Any]]  # PMX rigid bodies: mass, collision group and mask, damping
    colliders: list[dict[str, Any]]  # static capsules: name, bone, rest [4][4], radius, half, axis, group, mask

    def write(self, path: Path, bones: list[str], deltas: Array, frames: list[int]) -> None:
        """deltas [frame, bone, 4, 4] are armature-space motion from the bind pose."""
        lists = ("names", "name_j", "parent", "children", "tie_width", "radius", "bodies", "colliders")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, meta=json.dumps({name: getattr(self, name) for name in lists}), head=self.head, tail=self.tail,
                            matrix=self.matrix, world=self.world, bones=np.array(bones), deltas=deltas, frames=np.array(frames),
                            start=frames[0])
