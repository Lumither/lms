"""The recorded character mesh: rest geometry, skin weights and skin matrices per frame."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import torch
from torch import Tensor

from lms.frames import Frames
from lms.interop import npz


@dataclass(frozen=True)
class SurfaceRecording:
    """All vertices and triangles of the character. Loading takes about 150 MB for the skin matrices of a whole clip."""

    rest: Tensor  # [vertex, 3] bind pose, armature space, float64
    tris: Tensor  # [triangle, 3] int32
    tri_material: Tensor  # [triangle] index into materials
    tri_region: Tensor  # [triangle] index into regions
    collide: Tensor  # [triangle] bool: part of the visible body surface
    weights_index: Tensor  # [vertex, 4] bones, int32
    weights: Tensor  # [vertex, 4] float32
    skin: Tensor  # [frame, bone, 3, 4] float32 skin matrices, armature space
    frames: Tensor  # [frame] frame numbers
    world: Tensor  # [4, 4] armature to world, float64
    bones: list[str]
    bones_j: list[str]  # Japanese PMX names
    materials: list[str]
    regions: list[str]

    @classmethod
    def load(cls, path: Path) -> SurfaceRecording:
        arrays = npz.read(path, *(f.name for f in fields(cls)))
        return cls(**arrays | dict(rest=arrays["rest"].double(), world=arrays["world"].double()))

    @property
    def recorded(self) -> Frames:
        return Frames(int(self.frames[0]), int(self.frames[-1]))

    def in_material(self, *names: str) -> Tensor:
        """[triangle] bool."""
        return torch.isin(self.tri_material, torch.tensor([self.materials.index(n) for n in names]))

    def in_region(self, *names: str) -> Tensor:
        """[triangle] bool."""
        return torch.isin(self.tri_region, torch.tensor([self.regions.index(n) for n in names]))
