"""Geometry measurements of finished runs.

They read caches and recordings; nothing is simulated.

What is measured is the mesh that gets rendered: the skirt and overlay as embedded in the simulated sheets,
and the skinned character.
Definitions used by every measurement here:

- **Crossing**: an edge that passes through a triangle, border included,
  with its ends strictly on opposite sides of the plane and each farther than TOUCH from it.
  Neither end needs to be inside the body, so a thin sheet pierced by a limb counts.
- **Touching**: an edge within TOUCH of a triangle that crosses none.
  Never counted as crossing.
- **Edges, not pairs**: an edge through five triangles is one crossing edge.
- **Frame with a hit**: at least one crossing edge in either direction,
  A's edges through B's triangles or B's edges through A's.

Caches store garment positions with about 0.2 mm resolution (physics.cloth.mesh_garment.playback_arrays),
so a crossing shallower than that may be storage rounding.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from lms.engine.identity import measuring_code
from lms.engine.run import Run
from lms.frames import Frames
from lms.geometry import mesh_edges
from lms.motion.surface_recording import SurfaceRecording
from lms.physics.cloth.embedding import render_positions
from lms.physics.contact.character_surface import thigh_skin
from lms.physics.contact.lower_body import LowerBody
from lms.physics.contact.triangle_tree import TriangleTree
from lms.physics.native import bone_library
from lms.workspace.paths import MEASUREMENTS

TOUCH = 1e-6  # metres
DEPTH_SAMPLES = 33  # points along a crossing edge, ends included
# PMX material slots of the rendered garment. The overlay is the transparent sheet with its trims.
PARTS = {"outer skirt": ("q01",), "inner lining": ("q02",), "overlay": ("q201", "q202", "q302")}


# ---------------------------------------------------------------------------
# Edge and triangle intersection


@dataclass(frozen=True)
class EdgeHits:
    """How the edges of one mesh meet the triangles of another. `crossing` and `touching` are disjoint."""

    crossing: Tensor  # sorted edge indices
    touching: Tensor


def edge_hits(points: Tensor, edges: Tensor, target_points: Tensor, target_tri: Tensor) -> EdgeHits:
    """Classify each edge [e, 2] against a triangle mesh in the same space (metres), per the module's definitions.

    Degenerate triangles have no plane: they can be touched but not crossed."""
    if not len(edges) or not len(target_tri):
        return EdgeHits(*(torch.zeros(0, dtype=torch.long) for _ in range(2)))
    points, target_points = points.double(), target_points.double()
    target = TriangleTree(bone_library(), target_points, target_tri)
    a, b = (points[edges[:, k].long()] for k in (0, 1))
    near = torch.nonzero(torch.isfinite(target.nearest(a, b, TOUCH)[:, 0]))[:, 0]
    through = [_crosses(a[e], b[e], target_points[target_tri[target.query(a[e], b[e], TOUCH).tri.long()].long()]) for e in near.tolist()]
    through = torch.tensor(through, dtype=torch.bool)
    return EdgeHits(near[through], near[~through])


def both_ways(a: Tensor, a_tri: Tensor, a_edges: Tensor, b: Tensor, b_tri: Tensor, b_edges: Tensor) -> tuple[EdgeHits, EdgeHits]:
    """A's edges against B's triangles, and B's edges against A's. Points a and b share one space (metres)."""
    return edge_hits(a, a_edges, b, b_tri), edge_hits(b, b_edges, a, a_tri)


def _crosses(a: Tensor, b: Tensor, triangles: Tensor) -> bool:
    """Whether segment ab crosses any of [n, 3, 3] triangles."""
    origin, second, third = triangles.unbind(1)
    u, v = second - origin, third - origin
    normal = torch.linalg.cross(u, v)
    area = torch.linalg.vector_norm(normal, dim=1)
    flat = area < 1e-18
    normal = normal / torch.where(flat, 1.0, area)[:, None]
    side_a, side_b = ((a - origin) * normal).sum(1), ((b - origin) * normal).sum(1)
    through = ~flat & (side_a.abs() > TOUCH) & (side_b.abs() > TOUCH) & ((side_a > 0) != (side_b > 0))
    origin, u, v, side_a, side_b = (t[through] for t in (origin, u, v, side_a, side_b))
    p = a + (side_a / (side_a - side_b))[:, None] * (b - a) - origin
    uu, uv, vv, pu, pv = ((x * y).sum(1) for x, y in ((u, u), (u, v), (v, v), (p, u), (p, v)))
    scale = uu * vv - uv * uv
    beta, gamma = (vv * pu - uv * pv) / scale, (uu * pv - uv * pu) / scale
    border = 1e-9  # relative; an edge through a shared triangle border must hit at least one side
    return bool(((beta >= -border) & (gamma >= -border) & (beta + gamma <= 1 + border)).any())


# ---------------------------------------------------------------------------
# Reports


@dataclass(frozen=True)
class Crossings:
    """Counts per measured frame for one pair of surfaces A and B (for the thigh check, B is the thigh)."""

    a_edges: Tensor  # A's edges crossing B
    b_edges: Tensor  # B's edges crossing A
    touching: Tensor  # edges of either that touch without crossing
    depth: Tensor | None = None  # metres: deepest sampled point of A's crossing edges inside the body, 0 without one

    @property
    def frames_with_hit(self) -> int:
        return int(((self.a_edges + self.b_edges) > 0).sum())


@dataclass(frozen=True)
class Report:
    """One measurement of one run. `pairs` is empty exactly when `unavailable` says why."""

    record: dict[str, Any]  # what identifies the measurement: metric and code, run, frames, stride
    frames: Tensor
    pairs: dict[str, Crossings]
    unavailable: str | None = None

    @property
    def key(self) -> str:
        return hashlib.sha256(json.dumps(self.record, sort_keys=True).encode()).hexdigest()[:12]

    def save(self, folder: Path = MEASUREMENTS) -> Path:
        """Write the per-frame numbers as JSON, beside nothing that a simulation reads."""
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.record['metric']}-{self.record['run']}-{self.key}.json"
        pairs = {name: dict(a_edges=c.a_edges.tolist(), b_edges=c.b_edges.tolist(), touching=c.touching.tolist(),
                            depth_m=None if c.depth is None else c.depth.tolist()) for name, c in self.pairs.items()}
        path.write_text(json.dumps(dict(record=self.record, unavailable=self.unavailable, frames=self.frames.tolist(), pairs=pairs), indent=1))
        return path

    def __str__(self) -> str:
        title = f"{self.record['metric']} of {self.record['run']}, frames {self.record['frames']} every {self.record['stride']}"
        if self.unavailable:
            return f"{title}: unavailable, {self.unavailable}"
        lines = [title]
        for name, c in self.pairs.items():
            worst = int((c.a_edges + c.b_edges).argmax())
            depth = "" if c.depth is None else f", sampled depth up to {1000 * c.depth.max():.1f} mm"
            lines.append(f"  {name:28} {c.frames_with_hit:4d} of {len(self.frames)} frames hit, at most {c.a_edges[worst]} + "
                         f"{c.b_edges[worst]} edges (frame {self.frames[worst]}){depth}")
        return "\n".join(lines)


def _report(metric: str, run: Run, frames: Frames, stride: int) -> Report:
    if stride < 1:
        raise ValueError("stride must be at least 1")
    record = dict(metric=metric, code=measuring_code(), run=run.path.stem, frames=str(frames), stride=stride)
    measured = torch.arange(frames.first, frames.last + 1, stride)
    missing = None
    if not run.frames.covers(frames):
        missing = f"the run covers only {run.frames}"
    elif run.garment_arrays() is None:
        missing = "the run has no simulated garment mesh"
    return Report(record, measured, {}, missing)


def part_triangles(garment: dict[str, Any], slots: Iterable[str]) -> Tensor:
    names = garment["garment_materials"]
    wanted = torch.tensor([names.index(s) for s in slots if s in names], dtype=torch.long)
    return garment["garment_render_tri"][torch.isin(garment["garment_render_material"].long(), wanted)]


# ---------------------------------------------------------------------------
# Measurements


def thigh_crossings(run: Run, *, frames: Frames, stride: int = 1, surface: Path | None = None) -> Report:
    """Where the rendered garment passes through the skin of either thigh, per garment part.

    The thigh is the character's own skinned body triangles labelled "thigh": not the collision mesh,
    and without the garter band.
    In each Crossings, A is the garment part and B the thigh.
    `depth` is sampled at DEPTH_SAMPLES points along A's crossing edges against the closed lower-body surface
    (simulation/lower_body.py), so it underestimates between samples and ignores thigh edges piercing the cloth.

    Every `stride`-th frame from frames.first is measured. surface overrides the recording named by the run,
    for caches that do not name one.
    A run without a garment mesh, a range outside it,
    or a missing recording gives a report marked unavailable, never zeros."""
    report = _report("thigh-crossings", run, frames, stride)
    surface = surface or run.surface
    if report.unavailable or surface is None:
        return Report(report.record, report.frames, {}, report.unavailable or
                      "the character surface this run was simulated against is missing or has changed")
    garment = run.garment_arrays()
    assert garment is not None
    character = SurfaceRecording.load(surface)
    thigh, body = thigh_skin(character), LowerBody(character)
    thigh_edges = mesh_edges(thigh.tri)
    parts = {name: part_triangles(garment, slots) for name, slots in PARTS.items()}
    counts: dict[str, list[tuple[int, int, int, float]]] = {name: [] for name in parts}
    for frame in report.frames.tolist():
        cloth = render_positions(garment, frame - run.frames.first)
        skin = thigh.pose(frame).clone()
        body.pose(frame)
        for name, triangles in parts.items():
            edges = mesh_edges(triangles)
            into_thigh, into_cloth = both_ways(cloth, triangles, edges, skin, thigh.tri, thigh_edges)
            counts[name].append((len(into_thigh.crossing), len(into_cloth.crossing), len(into_thigh.touching) + len(into_cloth.touching),
                                 _sampled_depth(body, cloth, edges[into_thigh.crossing])))
    return Report(report.record, report.frames, {name: _crossings(rows) for name, rows in counts.items()})


def layer_crossings(run: Run, *, frames: Frames, stride: int = 1) -> Report:
    """Where rendered garment parts pass through each other.
    Independent of the body and of thigh_crossings.

    Parts meet at seams by construction; edges that only share a seam position touch and are not crossings.
    A part folding through itself is not measured."""
    report = _report("layer-crossings", run, frames, stride)
    if report.unavailable:
        return report
    garment = run.garment_arrays()
    assert garment is not None
    parts = {name: part_triangles(garment, slots) for name, slots in PARTS.items()}
    names = list(parts)
    pairs = [(a, b) for k, a in enumerate(names) for b in names[k + 1:]]
    counts: dict[str, list[tuple[int, int, int, float]]] = {f"{a} / {b}": [] for a, b in pairs}
    for frame in report.frames.tolist():
        x = render_positions(garment, frame - run.frames.first)
        for a, b in pairs:
            a_into_b = edge_hits(x, mesh_edges(parts[a]), x, parts[b])
            b_into_a = edge_hits(x, mesh_edges(parts[b]), x, parts[a])
            counts[f"{a} / {b}"].append((len(a_into_b.crossing), len(b_into_a.crossing), len(a_into_b.touching) + len(b_into_a.touching), 0.0))
    return Report(report.record, report.frames, {name: _crossings(rows, depth=False) for name, rows in counts.items()})


def _crossings(rows: list[tuple[int, int, int, float]], depth: bool = True) -> Crossings:
    table = torch.tensor(rows, dtype=torch.float64)
    a, b, touching = table[:, :3].long().unbind(1)
    return Crossings(a, b, touching, table[:, 3] if depth else None)


def _sampled_depth(body: LowerBody, points: Tensor, edges: Tensor) -> float:
    """Largest distance inside the closed lower body over samples on the edges (m), 0 if all are outside."""
    if not len(edges):
        return 0.0
    s = torch.linspace(0, 1, DEPTH_SAMPLES, dtype=torch.float64)[:, None, None]
    start, end = points[edges.long()].unbind(1)
    samples = ((1 - s) * start + s * end).reshape(-1, 3)
    return max(0.0, -float(body.signed_distance(samples).distance.min()))
