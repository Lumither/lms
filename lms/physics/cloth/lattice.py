"""Builds the lattice skirt and its outer panels on the PMX skirt bones. physics.bones solves them."""

from __future__ import annotations

from lms.motion.bone_channels import DrivenBone
from lms.motion.character import HIPS, SKIRT_COLS, SKIRT_ROWS
from lms.motion.rig import RigData
from lms.physics.guides import Cluster, Edge, Guides, Segment, Tether
from lms.physics.parameters import Params


def skirt_lattice(g: Guides, rig: RigData, p: Params, layer: str) -> list[list[int]]:
    """A ring lattice on the skirt bones: rows hang from the hips, columns follow the bone chains.

    layer is "skirt" or "panel", the outer transparent panels on their own copy of the bones.
    Returns particle indices [row][column]."""
    J, prefix = rig.J, "" if layer == "skirt" else "P_"
    hips = g.follow(J[HIPS])
    inner = layer == "skirt"
    mass, drag = (p.skirt_mass, p.skirt_drag) if inner else (p.panel_mass, p.panel_drag)
    rate = p.skirt_shape if inner else p.panel_shape
    column, ring, shear, radius = ((p.skirt_column, p.skirt_ring, p.skirt_shear, p.skirt_radius) if inner
                                   else (p.panel_column, p.panel_ring, p.panel_shear, p.panel_radius))
    # Row 6 bones are PMX end markers; their tails fold back up 90 mm. Without them the
    # lattice ends at their heads, which the row-5 tails already reach.
    last = SKIRT_ROWS if p.skirt_end_markers else SKIRT_ROWS - 1
    grid = [[0] * SKIRT_COLS for _ in range(last + 1)]
    for r in range(last + 1):
        for c in range(SKIRT_COLS):
            bone = J[f"{prefix}スカート_{min(r, SKIRT_ROWS - 1)}_{c}"]
            pos = rig.bone_head(bone) if r < SKIRT_ROWS else rig.bone_tail(bone)
            grid[r][c] = g.add(f"{layer}{r}_{c}", pos, 0.0 if r == 0 else 1 / mass, drag, hips, layer)
    for c in range(SKIRT_COLS):
        path = 0.0
        for r in range(last + 1):
            i, right = grid[r][c], grid[r][(c + 1) % SKIRT_COLS]
            g.edges.append(Edge(i, right, ring, "ring"))
            g.segments.append(Segment(i, right, radius, layer))
            if r:
                up = grid[r - 1][c]
                g.edges.append(Edge(up, i, column, "column"))
                g.edges.append(Edge(up, right, shear, "shear"))
                g.edges.append(Edge(grid[r - 1][(c + 1) % SKIRT_COLS], i, shear, "shear"))
                g.segments.append(Segment(up, i, radius, layer))
                path += g.distance(up, i)
                g.tethers.append(Tether(grid[0][c], i, path))
                rows = range(r - 1, min(r + 2, last + 1))
                g.clusters.append(Cluster([grid[a][(c + d) % SKIRT_COLS] for a in rows for d in (-1, 0, 1)], rate))
    for c in range(SKIRT_COLS):
        for r in range(last):
            lateral = (grid[r][c - 1], grid[r][(c + 1) % SKIRT_COLS])
            g.bones.append(DrivenBone(J[f"{prefix}スカート_{r}_{c}"], grid[r][c], grid[r + 1][c], lateral, layer))
    return grid
