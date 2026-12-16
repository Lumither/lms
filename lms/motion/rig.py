"""The recorded rig: bones and collision bodies in the bind pose, and how every recorded bone moves."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from lms.frames import Frames
from lms.interop import npz


@dataclass
class Collider:
    """A capsule, or a sphere when half is 0, fixed to a bone. Armature units in the bind pose."""

    name: str
    bone: str
    rest: Tensor  # [4, 4]
    radius: float
    half: float  # half length of its axis
    axis: int  # local axis it lies along
    group: int = 0  # PMX collision group
    mask: int = 0  # PMX groups it does not collide with, one bit each

    def as_dict(self) -> dict[str, Any]:
        """JSON form stored with runs."""
        return vars(self) | dict(rest=self.rest.tolist())

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Collider:
        fields: dict[str, Any] = d | dict(rest=torch.tensor(d["rest"], dtype=torch.float64))
        return cls(**fields)


@dataclass
class RigData:
    """The armature in the bind pose, armature space. Arrays are float64."""

    names: list[str]
    name_j: list[str]  # Japanese PMX names
    parent: list[int]
    children: list[list[str]]
    head: Tensor  # [bone, 3]
    tail: Tensor  # [bone, 3]
    matrix: Tensor  # [bone, 4, 4]
    world: Tensor  # [4, 4] armature to world
    tie_width: list[float]
    radius: dict[str, float]
    colliders: list[Collider]
    bodies: dict[str, dict[str, Any]] = field(default_factory=dict)  # PMX rigid body by bone: mass, group, mask, damping

    def __post_init__(self) -> None:
        self.index = {n: i for i, n in enumerate(self.names)}
        self.J = {j: n for n, j in zip(self.names, self.name_j) if j}

    def bone_head(self, name: str) -> Tensor:
        return self.head[self.index[name]]

    def bone_tail(self, name: str) -> Tensor:
        return self.tail[self.index[name]]

    def bone_matrix(self, name: str) -> Tensor:
        return self.matrix[self.index[name]]

    def bone_parent(self, name: str) -> str | None:
        p = self.parent[self.index[name]]
        return self.names[p] if p >= 0 else None

    def depth(self, name: str) -> int:
        d, p = 0, self.bone_parent(name)
        while p is not None:
            d, p = d + 1, self.bone_parent(p)
        return d

    def jname(self, name: str) -> str:
        return self.name_j[self.index[name]]


@dataclass
class RigMotion:
    """The recorded rig in motion.

    deltas [frame, bone, 4, 4] are armature-space transforms from the bind pose, float64, for the bones in `bones`."""

    rig: RigData
    bones: list[str]
    deltas: Tensor
    frames: Frames

    def poses(self, frames: Frames) -> Tensor:
        """[frame, bone, 4, 4] for an inclusive range; a view of the recording."""
        if not self.frames.covers(frames):
            raise ValueError(f"Frames {frames} are outside the recording's {self.frames}")
        return self.deltas[frames.first - self.frames.first : frames.last - self.frames.first + 1]

    @property
    def columns(self) -> dict[str, int]:
        """Position of each bone in the bone dimension of `deltas`."""
        return {bone: k for k, bone in enumerate(self.bones)}


def load_rig_motion(path: Path) -> RigMotion:
    d = npz.read(path, "meta", "head", "tail", "matrix", "world", "bones", "deltas", "frames")
    meta = json.loads(d["meta"])
    colliders = [Collider.from_dict(c) for c in meta.pop("colliders")]
    rig = RigData(**meta, colliders=colliders, **{name: d[name].double() for name in ("head", "tail", "matrix", "world")})
    frames = Frames(int(d["frames"][0]), int(d["frames"][-1]))
    if len(d["frames"]) != len(frames):
        raise ValueError(f"{path.name} skips frames")
    return RigMotion(rig, d["bones"], d["deltas"], frames)
