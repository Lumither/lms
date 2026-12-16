"""The particle system that stands in for hair, tie and lattice skirt: what is connected to what, at rest.

Positions and lengths are armature units in the bind pose; the solver converts them to world metres.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import torch
from torch import Tensor

from lms.motion.bone_channels import DrivenBone


class Edge(NamedTuple):
    """Keeps two particles at their rest distance."""

    a: int
    b: int
    compliance: float  # m/N
    kind: str  # column, ring, shear, hair, bend or volume


class Tether(NamedTuple):
    """Keeps a particle within its rest path length of a pinned one."""

    anchor: int
    particle: int
    length: float


class Cluster(NamedTuple):
    """Particles pulled towards their rest shape as one rigid patch."""

    members: list[int]
    rate: float  # 1/s


class Outside(NamedTuple):
    """Keeps an outer particle radially outside an inner one, seen from a source bone."""

    outer: int
    inner: int
    source: int
    gap: float  # metres


class Segment(NamedTuple):
    """A capsule between two particles that collides."""

    a: int
    b: int
    radius: float
    group: str  # skirt, panel, tie, or hair + side + strand


class Rod(NamedTuple):
    """An elastic rod segment between two particles."""

    a: int
    b: int
    fraction: float  # arc position of its midpoint, 0 at the root and 1 at the longest tip
    material: str  # hair or tie


class CurvePoint(NamedTuple):
    """A point carried by the simulated curve between two particles."""

    a: int
    b: int
    t: float


@dataclass
class Guides:
    """Particles and everything that acts on them. Particle indices are positions in `names`."""

    names: list[str] = field(default_factory=list)
    rest: list[Tensor] = field(default_factory=list)  # [3] each, float64
    inv: list[float] = field(default_factory=list)  # inverse mass (1/kg); 0 is pinned to its source bone
    drag: list[float] = field(default_factory=list)  # 1/s
    source: list[int] = field(default_factory=list)  # bone a particle would follow rigidly, index into sources
    group: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)  # bone names
    edges: list[Edge] = field(default_factory=list)
    tethers: list[Tether] = field(default_factory=list)
    clusters: list[Cluster] = field(default_factory=list)
    outside: list[Outside] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    bones: list[DrivenBone] = field(default_factory=list)
    rods: list[Rod] = field(default_factory=list)
    bends: list[tuple[int, int]] = field(default_factory=list)  # rod, next rod
    rod_lateral: dict[int, Tensor] = field(default_factory=dict)  # root rod -> lateral axis
    evaluate: dict[int, CurvePoint] = field(default_factory=dict)  # particles that only follow the curve

    def add(self, name: str, rest: Tensor, inv: float, drag: float, source: int, group: str) -> int:
        """Append a particle and return its index."""
        self.names.append(name)
        self.rest.append(rest)
        self.inv.append(inv)
        self.drag.append(drag)
        self.source.append(source)
        self.group.append(group)
        return len(self.names) - 1

    def follow(self, bone: str) -> int:
        """Index of a source bone, adding it on first use."""
        if bone not in self.sources:
            self.sources.append(bone)
        return self.sources.index(bone)

    def distance(self, i: int, j: int) -> float:
        return float(torch.linalg.vector_norm(self.rest[i] - self.rest[j]))


def part(group: str) -> str:
    """skirt, panel, tie or hair: the part a particle or segment group belongs to."""
    return "hair" if group.startswith("hair") else group


def arc_length(points: list[Tensor]) -> list[float]:
    """Distance along a polyline from its first point to each point."""
    steps = torch.linalg.vector_norm(torch.diff(torch.stack(points), dim=0), dim=1)
    return [0.0, *torch.cumsum(steps, 0).tolist()]
