"""Segments and triangle meshes. All functions work in whatever space their points share.

Points are floating tensors [n, 3], triangles and edges integer tensors.
"""

from __future__ import annotations

import torch
from torch import Tensor


def segment_distance(p: Tensor, q: Tensor) -> Tensor:
    """Closest distance between segments p[..., 2, 3] and q[..., 2, 3] (Ericson, Real-Time Collision Detection, 5.1.9).
    A segment whose ends coincide is a point."""
    d1, d2 = p[..., 1, :] - p[..., 0, :], q[..., 1, :] - q[..., 0, :]
    r = p[..., 0, :] - q[..., 0, :]
    a, e = (d1 * d1).sum(-1), (d2 * d2).sum(-1)
    f, c, b = (d2 * r).sum(-1), (d1 * r).sum(-1), (d1 * d2).sum(-1)
    p_extends, q_extends = a > 1e-12, e > 1e-12
    denominator = a * e - b * b
    alone = torch.where(p_extends, (-c / a.clamp_min(1e-12)).clamp(0, 1), 0.0)  # closest point of p to the start of q
    s = torch.where(denominator > 1e-12, ((b * f - c * e) / denominator.clamp_min(1e-12)).clamp(0, 1), 0.0)
    s = torch.where(q_extends, torch.where(p_extends, s, 0.0), alone)
    t = torch.where(q_extends, (b * s + f) / e.clamp_min(1e-12), 0.0)
    s = torch.where(t < 0, alone, s)
    s = torch.where(t > 1, torch.where(p_extends, ((b - c) / a.clamp_min(1e-12)).clamp(0, 1), 0.0), s)
    t = t.clamp(0, 1)
    return torch.linalg.vector_norm(p[..., 0, :] + d1 * s[..., None] - q[..., 0, :] - d2 * t[..., None], dim=-1)


def weld(x: Tensor, tolerance: float = 1e-5) -> tuple[Tensor, Tensor]:
    """Merge points that round to the same grid cell.
    Returns the welded index of every point, and one original point per welded index."""
    _, welded = torch.unique(torch.round(x / tolerance).long(), dim=0, return_inverse=True)
    count = int(welded.max()) + 1
    representative = torch.zeros(count, dtype=torch.long).scatter_reduce(0, welded, torch.arange(len(x)), "amax", include_self=False)
    return welded, representative


def directed_edges(tri: Tensor) -> Tensor:
    """[3 t, 2]: all first edges (corners 0, 1), then all second, then all third."""
    return torch.cat((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))


def mesh_edges(tri: Tensor) -> Tensor:
    """Unique undirected edges [n, 2], sorted."""
    return torch.unique(directed_edges(tri).sort(1).values, dim=0)


def interior_edges(tri: Tensor) -> Tensor:
    """[m, 4]: edge a, b and the two opposite vertices of every edge shared by exactly two faces."""
    opposite: dict[tuple[int, int], list[int]] = {}
    for face in tri.tolist():
        for k in range(3):
            a, b, c = face[k], face[(k + 1) % 3], face[(k + 2) % 3]
            opposite.setdefault((min(a, b), max(a, b)), []).append(c)
    return torch.tensor([(*edge, *c) for edge, c in opposite.items() if len(c) == 2], dtype=tri.dtype).reshape(-1, 4)


def boundary_loops(tri: Tensor) -> list[list[int]]:
    """Ordered vertex loops around the holes of a triangle mesh."""
    directed = directed_edges(tri)
    _, inverse, count = torch.unique(directed.sort(1).values, dim=0, return_inverse=True, return_counts=True)
    following: dict[int, int] = {}
    for a, b in directed[count[inverse] == 1].tolist():
        following.setdefault(a, b)
    loops, seen = [], set()
    for start in following:
        loop, v = [], start
        while v in following and v not in seen:
            seen.add(v)
            loop.append(v)
            v = following[v]
        if len(loop) > 2:
            loops.append(loop)
    return loops


def subdivide(points: Tensor, tri: Tensor, levels: int) -> tuple[Tensor, Tensor, Tensor]:
    """Midpoint (1 to 4) subdivision.
    Returns points, triangles and, per point, the two points it lies between (itself twice for originals)."""
    parents = torch.arange(len(points), device=points.device)[:, None].expand(-1, 2)
    for _ in range(levels):
        edges, inverse = torch.unique(directed_edges(tri).sort(1).values, dim=0, return_inverse=True)
        ab, bc, ca = (len(points) + inverse).chunk(3)
        points = torch.cat((points, 0.5 * (points[edges[:, 0]] + points[edges[:, 1]])))
        parents = torch.cat((parents, edges))
        a, b, c = tri.unbind(1)
        tri = torch.cat([torch.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return points, tri, parents


def vertex_normals(x: Tensor, tri: Tensor) -> Tensor:
    """Unit normals [..., vertex, 3], weighted by triangle area. x [..., vertex, 3] may batch poses of one mesh."""
    tri = tri.long()
    a, b, c = (x[..., tri[:, k], :] for k in range(3))
    face = torch.linalg.cross(b - a, c - a)
    out = torch.zeros_like(x)
    for k in range(3):
        out = out.index_add(-2, tri[:, k], face)
    return out / torch.linalg.vector_norm(out, dim=-1, keepdim=True).clamp_min(1e-18)


def closest_on_triangles(points: Tensor, a: Tensor, b: Tensor, c: Tensor, normal_bias: float = 0.0) -> tuple[Tensor, Tensor]:
    """The closest triangle to each point, among the 24 with the nearest centroids, and barycentric coordinates [n, 3] there.

    normal_bias > 0 prefers triangles the point lies straight above, by penalizing the tangential part of the offset."""
    nearby = nearest_k(points, (a + b + c) / 3, min(24, len(a)))  # [n, k]
    normal = torch.linalg.cross(b - a, c - a)
    normal = normal / torch.linalg.vector_norm(normal, dim=1, keepdim=True).clamp_min(1e-18)
    p = points[:, None].expand(-1, nearby.shape[1], -1)
    on_triangle, bary = point_triangle(p, a[nearby], b[nearby], c[nearby])
    offset = p - on_triangle
    distance = torch.linalg.vector_norm(offset, dim=-1)
    if normal_bias:
        n = normal[nearby]
        distance = distance + normal_bias * torch.linalg.vector_norm(offset - (offset * n).sum(-1, keepdim=True) * n, dim=-1)
    best = distance.argmin(1, keepdim=True)  # the first of equals, so the nearest centroid wins a tie
    return nearby.gather(1, best)[:, 0], bary.gather(1, best[..., None].expand(-1, -1, 3))[:, 0]


def nearest_k(points: Tensor, candidates: Tensor, k: int, chunk: int = 2048) -> Tensor:
    """Indices [n, k] of the k nearest candidates, nearest first. Chunks bound the memory of the distance table."""
    exact = "donot_use_mm_for_euclid_dist"  # the faster mode loses digits between close points
    return torch.cat([torch.cdist(p, candidates, compute_mode=exact).topk(k, largest=False).indices for p in points.split(chunk)])


def point_triangle(p: Tensor, a: Tensor, b: Tensor, c: Tensor) -> tuple[Tensor, Tensor]:
    """Closest points [..., 3] on triangles and their barycentric coordinates [..., 3] (Ericson 5.1.5)."""
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2, d3, d4, d5, d6 = ((u * v).sum(-1) for v in (ap, bp, cp) for u in (ab, ac))
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    zero, one = torch.zeros_like(d1), torch.ones_like(d1)

    def ratio(x: Tensor, y: Tensor) -> Tensor:
        return x / torch.where(y.abs() > 1e-30, y, 1e-30)

    v, w = ratio(vb, va + vb + vc), ratio(vc, va + vb + vc)
    bary = torch.stack((1 - v - w, v, w), -1)
    along_ab, along_ac, along_bc = ratio(d1, d1 - d3), ratio(d2, d2 - d6), ratio(d4 - d3, (d4 - d3) + (d5 - d6))
    # The first region that holds wins: the three corners, then the three edges, else the interior.
    regions = (((d1 <= 0) & (d2 <= 0), (one, zero, zero)), ((d3 >= 0) & (d4 <= d3), (zero, one, zero)),
               ((d6 >= 0) & (d5 <= d6), (zero, zero, one)),
               ((vc <= 0) & (d1 >= 0) & (d3 <= 0), (1 - along_ab, along_ab, zero)),
               ((vb <= 0) & (d2 >= 0) & (d6 <= 0), (1 - along_ac, zero, along_ac)),
               ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), (zero, 1 - along_bc, along_bc)))
    for inside, coordinates in reversed(regions):
        bary = torch.where(inside[..., None], torch.stack(coordinates, -1), bary)
    return bary[..., :1] * a + bary[..., 1:2] * b + bary[..., 2:] * c, bary
