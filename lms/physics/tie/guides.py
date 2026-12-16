"""Builds the tie on its PMX bones, as a rod or as three columns of cloth. physics.bones solves it."""

from __future__ import annotations

import torch

from lms.assets import YYB_RIG
from lms.motion.bone_channels import DrivenBone
from lms.motion.character import CHEST
from lms.motion.rig import RigData
from lms.physics.guides import Cluster, Edge, Guides, Rod, Segment, Tether, arc_length
from lms.physics.parameters import Params


def tie_as_rod(g: Guides, rig: RigData, p: Params) -> None:
    """One chain of rod segments along the tie bones, its first segment pinned at the knot."""
    J = rig.J
    chest = g.follow(J[CHEST])
    chain = [J[f"D{k}"] for k in range(1, YYB_RIG.tie_bones + 1)]
    rows = ([rig.bone_head(b) for b in chain] + [rig.bone_tail(chain[-1])])[: p.tie_rows]
    along = arc_length(rows)
    centre = [g.add(f"tie{r}_2", pos, 0.0 if r < 2 else 1.0, p.tie_drag, chest, "tie") for r, pos in enumerate(rows)]
    for r in range(1, len(centre)):
        g.edges.append(Edge(centre[r - 1], centre[r], p.stretch, "column"))
        g.segments.append(Segment(centre[r - 1], centre[r], p.tie_radius, "tie"))
        if r > 1:
            g.bends.append((len(g.rods) - 1, len(g.rods)))
        else:
            g.rod_lateral[len(g.rods)] = rig.bone_matrix(chain[0])[:3, 0]
        g.rods.append(Rod(centre[r - 1], centre[r], 0.5 * (along[r - 1] + along[r]) / along[-1], "tie"))
    for r, bone in enumerate(chain[: len(centre) - 1]):
        g.bones.append(DrivenBone(bone, centre[r], centre[r + 1], None, "tie"))


def tie_as_cloth(g: Guides, rig: RigData, p: Params) -> None:
    """Three columns of particles held together by shape matching."""
    J = rig.J
    chest = g.follow(J[CHEST])
    chain = [J[f"D{k}"] for k in range(1, YYB_RIG.tie_bones + 1)]
    width = rig.tie_width
    rows = ([rig.bone_head(b) for b in chain] + [rig.bone_tail(chain[-1])])[: p.tie_rows]
    grid: list[list[int]] = []
    for r, pos in enumerate(rows):
        half = width[min(r, len(width) - 1)]
        row = [g.add(f"tie{r}_{k + 1}", pos + torch.tensor([k * half, 0, 0], dtype=torch.float64), 0.0 if r < 2 else 1 / p.tie_mass,
                     p.tie_drag, chest, "tie") for k in (-1, 0, 1)]
        grid.append(row)
        g.edges.append(Edge(row[0], row[1], p.stretch, "ring"))
        g.edges.append(Edge(row[1], row[2], p.stretch, "ring"))
        if r:
            for k in range(3):
                g.edges.append(Edge(grid[r - 1][k], row[k], p.stretch, "column"))
                g.segments.append(Segment(grid[r - 1][k], row[k], p.tie_radius, "tie"))
                g.tethers.append(Tether(grid[0][k], row[k], sum(g.distance(grid[a][k], grid[a + 1][k]) for a in range(r))))
            g.edges.append(Edge(grid[r - 1][0], row[1], p.stretch * 20, "shear"))
            g.edges.append(Edge(grid[r - 1][2], row[1], p.stretch * 20, "shear"))
    for r in range(2, len(grid)):
        g.clusters.append(Cluster([i for a in range(r - 1, min(r + 2, len(grid))) for i in grid[a]], p.tie_shape))
    for r, bone in enumerate(chain[: len(grid) - 1]):
        g.bones.append(DrivenBone(bone, grid[r][1], grid[r + 1][1], (grid[r][0], grid[r][2]), "tie"))
