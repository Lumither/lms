"""Triangles that move every frame, searchable by distance (csrc/contact.cpp)."""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from lms.motion.skinning import to_world
from lms.physics.native import D, F, I, MeshStruct, borrow


@dataclass
class Hits:
    """Triangles near a segment, in tree order."""

    tri: Tensor  # [hit] triangle index
    dist: Tensor  # [hit]
    s: Tensor  # [hit] segment parameter of the closest point
    bary: Tensor  # [hit, 3]
    point: Tensor  # [hit, 3] on the triangle
    normal: Tensor  # [hit, 3] unit face normal (winding order)


class TriangleTree:
    """A bounding-volume tree over triangles [t, 3] whose vertices move. Topology is fixed.

    `x` [n, 3] float64 holds the current positions and is read by native code; change it through `move`."""

    def __init__(self, library: Any, positions: Tensor, tri: Tensor) -> None:
        self.lib = library
        self.tri = tri.int().contiguous()
        self.x = positions.to(torch.float64, copy=True).contiguous()
        triangles = len(self.tri)
        self.struct = MeshStruct(nv=len(self.x), nt=triangles)
        self.struct.point(x=self.x, tri=self.tri, node=torch.zeros(2 * triangles, 3, dtype=torch.int32),
                          count=torch.zeros(2 * triangles, dtype=torch.int32), box=torch.zeros(2 * triangles, 6, dtype=torch.float64),
                          order=torch.zeros(triangles, dtype=torch.int32))
        library.mesh_build(ct.byref(self.struct))
        self.refit()

    def refit(self) -> None:
        """Update the boxes after `x` changed."""
        self.lib.mesh_refit(ct.byref(self.struct))

    def move(self, positions: Tensor) -> None:
        self.x.copy_(positions)
        self.refit()

    def query(self, a: Tensor, b: Tensor, radius: float, brute: bool = False, capacity: int = 512) -> Hits:
        """Every triangle within radius of segment ab (a point when a == b). brute skips the tree, for tests."""
        search = self.lib.mesh_segment_brute if brute else self.lib.mesh_segment_query
        while True:
            tri, data = torch.zeros(capacity, dtype=torch.int32), torch.zeros(capacity, 10, dtype=torch.float64)
            found = search(ct.byref(self.struct), borrow(a, D, "a"), borrow(b, D, "b"), radius, capacity, borrow(tri, I, "tri"),
                           borrow(data, D, "data"))
            if found <= capacity:
                break
            capacity = found
        d = data[:found]
        return Hits(tri[:found], d[:, 0], d[:, 1], torch.stack((1 - d[:, 2] - d[:, 3], d[:, 2], d[:, 3]), 1), d[:, 4:7], d[:, 7:10])

    def nearest(self, a: Tensor, b: Tensor, radius: float) -> Tensor:
        """Per segment a[k] b[k], its nearest triangle within radius, as [segment, 7] float64:
        distance (inf without one), triangle, segment parameter, barycentric v and w,
        and the side of the face it lies on: 1 front, -1 behind, 0 touching or crossing."""
        out = torch.zeros(len(a), 7, dtype=torch.float64)
        self.lib.mesh_nearest_batch(ct.byref(self.struct), len(a), borrow(a, D, "a"), borrow(b, D, "b"), radius, borrow(out, D, "out"))
        return out


class SkinnedVertices:
    """Native skinning of a fixed set of vertices, for stepping through a clip.
    motion.skinning.skin_points is the batched, differentiable equivalent."""

    def __init__(self, library: Any, rest: Tensor, weights_index: Tensor, weights: Tensor, world: Tensor) -> None:
        self.lib = library
        self.rest, self.world = rest.double().contiguous(), world.double()
        self.weights_index, self.weights = weights_index.int().contiguous(), weights.float().contiguous()
        self._armature = torch.zeros(len(rest), 3, dtype=torch.float64)

    def at(self, bones: Tensor) -> Tensor:
        """World positions [n, 3] float64 for skin matrices [bone, 3, 4] float32."""
        self.lib.mesh_skin(len(self.rest), borrow(self.rest, D, "rest"), borrow(self.weights_index, I, "weights_index"),
                           borrow(self.weights, F, "weights"), 4, borrow(bones.contiguous(), F, "bones"),
                           borrow(self._armature, D, "armature"))
        return to_world(self._armature, self.world)
