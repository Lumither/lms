"""The skirt and transparent overlay as simulated sheets, and how the rendered garment rides on them.

The sheets are the actual PMX garment, not the bone lattice:

- skirt: the outer face of the pleated skirt (material q01, the faces skinned to スカート bones),
  welded, because the PMX splits vertices along UV seams, and refined by midpoint subdivision.
  The 18 knife pleats are rest geometry: their folds are edges with a rest dihedral angle,
  and the fabric that makes them is all there (about 1.3 times the envelope circumference).
- overlay: the transparent dress (q201, the faces skinned to P_ bones) with its real front opening.

Both hang from the waist seam: vertices the PMX skins to body bones are pinned to their skinned positions.
Every rendered shell is subdivided the same way and embedded in its layer's sheet,
by barycentric coordinates plus an offset along the normal, so it shows the simulated folds.
q02, the inside face of the skirt, keeps its 2.8 mm offset that way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from lms.geometry import closest_on_triangles, interior_edges, subdivide, weld
from lms.motion.skinning import to_world
from lms.motion.surface_recording import SurfaceRecording
from lms.physics.cloth.embedding import Embedding, blended_normals, embedded_positions
from lms.physics.native import D, borrow, garment_library


class LayerSource(NamedTuple):
    """Where a layer comes from in the PMX."""

    sheet: str  # material simulated
    shells: tuple[str, ...]  # materials drawn on it
    bones: str  # name prefix of the bones its faces are skinned to


LAYERS = {"skirt": LayerSource("q01", ("q01", "q02"), "スカート"), "overlay": LayerSource("q201", ("q201", "q202", "q302"), "P_")}
SHELL_BIAS = 10.0  # keeps an offset shell next to a sharp fold embedded on its own panel


@dataclass
class Layer:
    name: str
    first: int  # first sheet vertex of this layer
    count: int


@dataclass
class Sheets:
    """The simulated geometry at rest."""

    layers: list[Layer]
    rest: Tensor  # [n, 3] world metres, float64
    rest_armature: Tensor  # [n, 3] armature space, for skinning the pins
    tri: Tensor  # [t, 3] int32
    tri_layer: Tensor  # [t] int32
    pinned: Tensor  # [n] bool
    pin_bones: Tensor  # [n, 4] body bones a pinned vertex is skinned to
    pin_weights: Tensor  # [n, 4] float32
    bend: Tensor  # [b, 4] int32: edge a, b and the two opposite vertices
    rest_angle: Tensor  # [b] radians, signed


@dataclass
class Shells:
    """The rendered garment and where each part of it comes from."""

    tri: Tensor  # [t, 3] int32
    material: Tensor  # [t] index into the recording's materials
    source: Tensor  # [t] PMX triangle each came from
    corner_bary: Tensor  # [t, 3, 3] corner positions within that PMX triangle, for UVs
    embedding: Embedding
    hidden: Tensor  # PMX vertices used by garment faces only; playback hides them in the skinned body


def garment_sheets(recording: SurfaceRecording, levels: dict[str, int], waistband: bool = True) -> tuple[Sheets, Shells]:
    """Build both layers, each subdivided `levels[layer]` times.
    waistband also pins the top row of the skirt chains, which the PMX anchors to the hips."""
    X, T = recording.rest, recording.tris.long()
    welded, representative = weld(X)
    weights, index = recording.weights.double(), recording.weights_index.long()
    is_body_bone = ~_bones_named(recording, "スカート", "P_")
    lower_body = recording.bones.index("下半身")

    layers: list[Layer] = []
    sheet: dict[str, list[Tensor]] = {k: [] for k in ("rest", "tri", "layer", "pinned", "bones", "weights")}
    shell: dict[str, list[Tensor]] = {k: [] for k in ("rest", "tri", "material", "source", "corner", "embed_tri", "embed_bary")}
    vertices = triangles = shell_vertices = 0
    for number, (name, source) in enumerate(LAYERS.items()):
        garment_bone = _bones_named(recording, source.bones)
        garment_weight = (weights * garment_bone[index]).sum(1)
        on_garment = (garment_weight[T] > 0).any(1)

        used, tri = torch.unique(welded[T[recording.in_material(source.sheet) & on_garment]], return_inverse=True)
        pmx = representative[used]  # PMX vertex of each unrefined sheet vertex
        points, tri, parents = subdivide(X[pmx], tri, levels[name])
        pinned = garment_weight[pmx] < 0.5
        if waistband:
            pinned |= _in_top_row(recording, pmx, source.bones)
        origin = torch.arange(len(pmx))  # unrefined vertex whose weights a vertex uses
        pinned, origin = _inherit(pinned, origin, parents)
        # Pins follow the body only: the garment's own bones are replaced by the lower body they hang from.
        bones, share = index[pmx[origin]], weights[pmx[origin]]
        layers.append(Layer(name, vertices, len(points)))
        sheet["rest"].append(points)
        sheet["tri"].append(tri + vertices)
        sheet["layer"].append(torch.full((len(tri),), number))
        sheet["pinned"].append(pinned)
        sheet["bones"].append(torch.where(is_body_bone[bones], bones, lower_body))
        sheet["weights"].append(share / share.sum(1, keepdim=True).clamp_min(1e-12))

        corners = [to_world(points, recording.world)[tri[:, k]] for k in range(3)]
        for material in source.shells:
            faces = torch.nonzero(recording.in_material(material) & on_garment)[:, 0]
            if not len(faces):
                continue
            rest, faces_tri, face, corner = _subdivided_shell(X, T[faces], levels[name])
            rest = to_world(rest, recording.world)
            on, bary = closest_on_triangles(rest, *corners, normal_bias=0.0 if material == source.sheet else SHELL_BIAS)
            shell["rest"].append(rest)
            shell["tri"].append(faces_tri + shell_vertices)
            shell["material"].append(torch.full((len(faces_tri),), recording.materials.index(material)))
            shell["source"].append(faces[face])
            shell["corner"].append(corner)
            shell["embed_tri"].append(on + triangles)
            shell["embed_bary"].append(bary)
            shell_vertices += len(rest)
        vertices += len(points)
        triangles += len(tri)

    rest_armature, tri = torch.cat(sheet["rest"]), torch.cat(sheet["tri"]).int()
    rest = to_world(rest_armature, recording.world)
    bend = interior_edges(tri)
    sheets = Sheets(layers, rest, rest_armature, tri, torch.cat(sheet["layer"]).int(), torch.cat(sheet["pinned"]),
                    torch.cat(sheet["bones"]).int(), torch.cat(sheet["weights"]).float(), bend, dihedral_angles(rest, bend))
    # The offset is measured along the blended normal; the small tangential remainder is dropped.
    flat = Embedding(torch.cat(shell["embed_tri"]), torch.cat(shell["embed_bary"]), torch.zeros(shell_vertices, dtype=rest.dtype))
    offset = ((torch.cat(shell["rest"]) - embedded_positions(rest, tri, flat)) * blended_normals(rest, tri, flat)).sum(1)
    origin = torch.cat(shell["source"])
    return sheets, Shells(torch.cat(shell["tri"]).int(), torch.cat(shell["material"]).int(), origin.int(), torch.cat(shell["corner"]),
                          Embedding(flat.tri.int(), flat.bary, offset), _garment_only_vertices(len(X), T, origin))


def _bones_named(recording: SurfaceRecording, *prefixes: str) -> Tensor:
    return torch.tensor([b.startswith(prefixes) for b in recording.bones])


def _in_top_row(recording: SurfaceRecording, vertices: Tensor, prefix: str) -> Tensor:
    """Whether each vertex's strongest bone is in row 0 of the skirt chains."""
    top = torch.tensor([b.startswith(prefix) and b.split("_")[-2] == "0" for b in recording.bones])
    strongest = recording.weights[vertices].argmax(1, keepdim=True)
    return top[recording.weights_index[vertices].gather(1, strongest)[:, 0].long()]


def _inherit(pinned: Tensor, origin: Tensor, parents: Tensor) -> tuple[Tensor, Tensor]:
    """Extend per-vertex data to refined vertices, whose parents come before them.
    A vertex between two pinned ones is pinned, so the seam stays on the body; weights come from the first parent."""
    pins, origins = pinned.tolist(), origin.tolist()
    for a, b in parents[len(pins):].tolist():
        pins.append(pins[a] and pins[b])
        origins.append(origins[a])
    return torch.tensor(pins), torch.tensor(origins)


def _subdivided_shell(X: Tensor, faces: Tensor, levels: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Vertices, triangles, the input face each triangle came from, and its corners' barycentrics there [t, 3, 3]."""
    used, tri = torch.unique(faces, return_inverse=True)
    points = X[used]
    corner = torch.eye(3, dtype=X.dtype).expand(len(tri), 3, 3)
    origin = torch.arange(len(tri))
    for _ in range(levels):
        points, tri, _ = subdivide(points, tri, 1)
        # subdivide turns face k of n into k, k+n, k+2n, k+3n with these corners.
        a, b, c = corner.unbind(1)
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        corner = torch.cat([torch.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
        origin = origin.repeat(4)
    return points, tri, origin, corner


def _garment_only_vertices(count: int, tris: Tensor, garment_tris: Tensor) -> Tensor:
    """Vertices no other face uses. The waist seam is shared with the shirt and stays, so no gap opens."""
    on_garment = torch.zeros(len(tris), dtype=torch.bool)
    on_garment[garment_tris] = True
    used, shared = torch.zeros(count, dtype=torch.bool), torch.zeros(count, dtype=torch.bool)
    used[tris[on_garment]] = True
    shared[tris[~on_garment]] = True
    return torch.nonzero(used & ~shared)[:, 0].int()


def dihedral_angles(x: Tensor, bend: Tensor) -> Tensor:
    """Signed dihedral angle (radians) of every bending edge, as the solver measures it."""
    angle = garment_library().garment_dihedral
    wings = x[bend[:, [2, 3, 0, 1]].long()].contiguous()  # [b, 4, 3]
    out = torch.zeros(len(bend), 13, dtype=torch.float64)  # the angle, then its gradient
    for corners, result in zip(wings, out):
        angle(borrow(corners, D, "corners"), borrow(result, D, "result"))
    return out[:, 0].clone()
