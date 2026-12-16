"""One frame of a mesh-cloth run, measured for drawing: crossings with the thighs, and fabric strain.

    python -m lms.metrics.frame_inspection RUN.npz FRAME OUT.npz

Crossings use the rendered garment and the rendered thigh skin, with the definitions of lms/metrics/crossings.py.
A crossing edge shows where two surfaces pass through each other.
It is neither a penetration depth nor a contact the solver found.

Strain uses the simulated sheets, the coarser meshes the rendered garment is embedded in.
It is the change of an edge's length relative to the rest length the solver used: +0.05 is 5% longer, -0.05 is 5% shorter.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from lms.engine.run import Run
from lms.geometry import mesh_edges
from lms.interop import npz
from lms.metrics.crossings import PARTS, both_ways, part_triangles
from lms.motion.surface_recording import SurfaceRecording
from lms.physics.cloth import MeshGarment
from lms.physics.cloth.embedding import render_positions
from lms.physics.cloth.sheets import garment_sheets
from lms.physics.contact.character_surface import thigh_skin

SHORTEST = 1e-6  # metres; a shorter rest edge has no meaningful strain


def edge_strain(points: Tensor, rest: Tensor, edges: Tensor) -> Tensor:
    """[edge] relative change of length from rest, for points and rest [vertex, 3] of one mesh in metres.
    NaN where the rest edge is shorter than SHORTEST."""
    now, before = (torch.linalg.vector_norm(x[edges[:, 0].long()] - x[edges[:, 1].long()], dim=-1) for x in (points, rest))
    return torch.where(before > SHORTEST, now / before.clamp_min(SHORTEST) - 1, torch.nan)


def inspect_frame(run: Run, frame: int) -> dict[str, Any]:
    """Segments in world metres and their values, as arrays for one archive.

    `unavailable` gives the reason for each measurement that is absent; nothing absent is returned as zero.
    Raises ValueError for a frame outside the run."""
    if not run.frames.first <= frame <= run.frames.last:
        raise ValueError(f"Frame {frame} is outside the run's {run.frames}")
    garment = run.garment_arrays()
    surface = run.surface
    if garment is None or surface is None:
        why = ("this run simulates the skirt as bones, not as a mesh" if garment is None
               else "the character surface this run was simulated against is missing or has changed")
        return dict(unavailable=json.dumps({"crossings": why, "strain": why}))
    character = SurfaceRecording.load(surface)
    position = frame - run.frames.first
    strain, why = _strain(run, garment, character, position)
    return dict(unavailable=json.dumps({"strain": why} if why else {}), world=garment["garment_world"],
                **_crossings(garment, character, frame, position), **strain)


def _crossings(garment: dict[str, Any], character: SurfaceRecording, frame: int, position: int) -> dict[str, Any]:
    """For cloth and thigh: edges that cross the other surface, and edges that only touch it.

    Cloth edges name vertices of the rendered garment, thigh edges vertices of the character's mesh."""
    thigh = thigh_skin(character)
    body_vertex = torch.unique(character.tris[character.in_region("thigh") & character.in_material("body01")]).int()
    assert torch.equal(character.rest[body_vertex.long()], thigh.rest)  # the thigh keeps the order of the body's vertices
    skin, cloth, thigh_edges = thigh.pose(frame).clone(), render_positions(garment, position), mesh_edges(thigh.tri)
    found: dict[str, list[Tensor]] = {name: [] for name in ("cloth_crossing", "cloth_touching", "thigh_crossing", "thigh_touching")}
    for slots in PARTS.values():
        triangles = part_triangles(garment, slots)
        edges = mesh_edges(triangles)
        from_cloth, from_thigh = both_ways(cloth, triangles, edges, skin, thigh.tri, thigh_edges)
        found["cloth_crossing"].append(edges[from_cloth.crossing])
        found["cloth_touching"].append(edges[from_cloth.touching])
        found["thigh_crossing"].append(thigh_edges[from_thigh.crossing])
        found["thigh_touching"].append(thigh_edges[from_thigh.touching])
    out: dict[str, Any] = {}
    crossed: dict[str, Tensor] = {}
    for name, parts in found.items():
        edges = torch.unique(torch.cat(parts), dim=0)  # parts share seams, and one thigh edge can meet several parts
        owner = name.partition("_")[0]
        if name.endswith("crossing"):
            crossed[owner] = edges
        elif len(edges) and len(crossed[owner]):  # an edge that touches one part and crosses another crosses
            edges = edges[~(edges[:, None] == crossed[owner][None]).all(-1).any(1)]
        out[f"{name}_edges"] = edges if owner == "cloth" else body_vertex[edges.long()]
        out[name] = (cloth if owner == "cloth" else skin)[edges.long()]
    return out


def _strain(run: Run, garment: dict[str, Any], character: SurfaceRecording, position: int) -> tuple[dict[str, Any], str | None]:
    """Strain on every edge of the simulated sheets, or why their rest shape cannot be trusted."""
    settings = run.physics.garment
    assert isinstance(settings, MeshGarment)  # only such runs store garment arrays
    sheets, _ = garment_sheets(character, {"skirt": settings.skirt_levels, "overlay": settings.overlay_levels}, settings.waistband)
    if not torch.equal(sheets.tri.long(), garment["garment_tri"].long()):
        return {}, "the sheets built now have another topology than those of the run"
    points = garment["garment_x"][position].double() + garment["garment_origin"][position].double()
    edges = mesh_edges(sheets.tri)
    rest = torch.linalg.vector_norm(sheets.rest[edges[:, 0].long()] - sheets.rest[edges[:, 1].long()], dim=-1)
    return dict(strain=edge_strain(points, sheets.rest, edges), strain_rest=rest, strain_edges=edges, strain_segments=points[edges.long()]), None


def main() -> int:
    parser = argparse.ArgumentParser(prog="lms.metrics.frame_inspection")
    parser.add_argument("run", type=Path)
    parser.add_argument("frame", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        npz.write(args.out, inspect_frame(Run.open(args.run), args.frame))
    except (ValueError, OSError) as error:
        print(f"error {error}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
