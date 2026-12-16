"""The closed lower body the garment collides with, and signed distance to it.

A collision-only copy of the PMX body: hips, thighs, shins and feet (body01),
plus the thigh-garter band (q04) that covers the gap between the two left-leg pieces.
Only the waist opening, the ankle openings under the boots and two small holes at the back of the waist are capped,
each by a fan to the loop's centroid skinned with the loop's mean weights.
The gap between the thighs, the knees and the crotch keep their real concave shape.
Inside and outside come from the generalized winding number, which tolerates the remaining slits and the non-manifold seam.
Nothing here changes the visible mesh or the PMX.
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass

import torch
from torch import Tensor

from lms.geometry import boundary_loops, weld
from lms.motion.surface_recording import SurfaceRecording
from lms.physics.contact.triangle_tree import SkinnedVertices, TriangleTree
from lms.physics.native import D, borrow, garment_library

REGIONS = ("hips", "thigh", "shin", "foot", "torso")
TOP = 1.1  # armature height above which the torso is left out
CAP_MAX = 60  # boundary loops up to this many vertices are capped (waist 58, ankles 26, back holes 10-11)


@dataclass(frozen=True)
class ClosedMesh:
    """The collision body at rest, armature space."""

    rest: Tensor  # [vertex, 3]
    tri: Tensor  # [triangle, 3]
    weights_index: Tensor  # [vertex, 4]
    weights: Tensor  # [vertex, 4]
    region: Tensor  # [triangle] index into the recording's regions, -1 on a cap


def closed_lower_body(recording: SurfaceRecording) -> ClosedMesh:
    X, T = recording.rest, recording.tris.long()
    part = (recording.in_material("body01") & recording.in_region(*REGIONS)) | recording.in_material("q04")
    part &= X[T].mean(1)[:, 2] < TOP
    welded, representative = weld(X)
    used, tri = torch.unique(welded[T[part]], return_inverse=True)
    source = representative[used]  # a PMX vertex per collision vertex
    rest, index, weights = X[source], recording.weights_index[source], recording.weights[source]
    points, indices, shares, faces = [rest], [index], [weights], [tri]
    count = len(rest)
    for loop in boundary_loops(tri):
        ring = rest[loop]
        height = ring[:, 2]
        if len(loop) > CAP_MAX or (height.max() - height.min() < 0.004 and 0.68 < height.mean() < 0.74):
            continue  # too large, or an edge of the thigh garter, whose gap the q04 band covers
        bones, share = _mean_weights(index[loop], weights[loop])
        points.append(ring.mean(0, keepdim=True))
        indices.append(bones)
        shares.append(share)
        # Boundary edges run against the missing faces' orientation, so this fan closes the mesh consistently.
        around = torch.tensor(loop)
        faces.append(torch.stack((around.roll(-1), around, torch.full_like(around, count)), 1))
        count += 1
    tri = torch.cat(faces)
    caps = torch.full((len(tri) - int(part.sum()),), -1, dtype=recording.tri_region.dtype)
    return ClosedMesh(torch.cat(points), tri.int(), torch.cat(indices), torch.cat(shares), torch.cat((recording.tri_region[part], caps)))


def _mean_weights(index: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
    """The four strongest bones of a group of vertices and their shares, each [1, 4]."""
    bones, where = torch.unique(index, return_inverse=True)
    total = torch.zeros(len(bones), dtype=torch.float64).index_add_(0, where.ravel(), weights.double().ravel())
    share, order = total.sort(descending=True, stable=True)
    share, strongest = share[:4], bones[order[:4]]
    pad = 4 - len(share)
    return (torch.nn.functional.pad(strongest, (0, pad))[None].to(index.dtype),
            torch.nn.functional.pad(share / share.sum(), (0, pad))[None].to(weights.dtype))


class LowerBody(TriangleTree):
    """The closed body at recorded frames, with signed-distance and winding queries in world metres."""

    def __init__(self, recording: SurfaceRecording, mesh: ClosedMesh | None = None) -> None:
        self.mesh = mesh = mesh or closed_lower_body(recording)
        self.skin = recording.skin
        self.position_of = {int(f): k for k, f in enumerate(recording.frames)}
        self.far = 2.0  # distance over node size beyond which a node's dipole stands in for its triangles
        library = garment_library()
        self.skinned = SkinnedVertices(library, mesh.rest, mesh.weights_index, mesh.weights, recording.world)
        self.dipoles = torch.zeros(2 * len(mesh.tri), 8, dtype=torch.float64)  # per tree node, for the winding number
        super().__init__(library, self.skinned.at(self.skin[0]), mesh.tri)

    def refit(self) -> None:
        super().refit()
        self.lib.body_winding_prepare(ct.byref(self.struct), borrow(self.dipoles, D, "dipoles"))

    def at(self, bones: Tensor) -> Tensor:
        """World positions [n, 3] for a pose, without moving the searchable body."""
        return self.skinned.at(bones)

    def pose(self, frame: int) -> Tensor:
        """Move to a recorded frame. Returns `x`, which the next call changes."""
        self.move(self.at(self.skin[self.position_of[frame]]))
        return self.x

    def winding(self, points: Tensor, far: float | None = None) -> Tensor:
        """Generalized winding number [n] of world points [n, 3]: 1 inside, 0 outside. far = 0 is exact and slow."""
        out = torch.zeros(len(points), dtype=torch.float64)
        self.lib.body_winding(ct.byref(self.struct), borrow(self.dipoles, D, "dipoles"), len(points), borrow(points, D, "points"),
                              self.far if far is None else far, borrow(out, D, "out"))
        return out

    def signed_distance(self, points: Tensor, band: float = 0.1) -> BodyDistance:
        """Distance of world points [n, 3] to the surface, searched within band metres."""
        out = torch.zeros(len(points), 9, dtype=torch.float64)
        self.lib.body_sdf(ct.byref(self.struct), borrow(self.dipoles, D, "dipoles"), len(points), borrow(points, D, "points"), band,
                          self.far, borrow(out, D, "out"))
        return BodyDistance(out[:, 0], out[:, 1].long(), out[:, 4:7], out[:, 7])


@dataclass(frozen=True)
class BodyDistance:
    distance: Tensor  # [n] metres, negative inside
    tri: Tensor  # [n] nearest triangle
    normal: Tensor  # [n, 3] outward direction
    winding: Tensor  # [n]
