"""How well the guides held together and how the parts moved, from a finished bone simulation.

These need the solver's rest lengths, contact rules and slack,
so a bake measures them while that state exists and stores the numbers with the run.
"""

from __future__ import annotations

import torch
from torch import Tensor

from lms.geometry import segment_distance
from lms.motion.character import SKIRT_COLS
from lms.physics.bones.simulation import BoneSimulation
from lms.physics.bones.solver import BoneSolver
from lms.physics.guides import part

FPS = 30
CHUNK = 500  # frames per step, to bound memory on a whole clip


def per_frame(run: BoneSimulation) -> dict[str, Tensor]:
    """Series [frame] per part: worst stretch (relative), acceleration (m/s^2), and depth inside the body (m);
    and the solver's time (ms)."""
    g, s, x = run.guides, run.solver, run.x
    out = {"ms": 1000 * run.step_seconds}
    parts = [part(group) for group in g.group]
    for name, kind in (("hair", "hair"), ("skirt", "column"), ("panel", "column"), ("tie", "column")):
        edges = [k for k, e in enumerate(g.edges) if parts[e.b] == name and e.kind == kind]
        if not edges:
            continue
        a, b = s.edge[edges].long().unbind(1)
        out[f"{name}_stretch"] = (torch.linalg.vector_norm(x[:, a] - x[:, b], dim=-1) / s.edge_data[edges, 0] - 1).abs().amax(1)
        free = x[:, [i for i, p in enumerate(parts) if p == name and s.free[i]]]
        acceleration = torch.zeros(len(x), dtype=x.dtype)
        acceleration[1:-1] = torch.linalg.vector_norm(free[2:] - 2 * free[1:-1] + free[:-2], dim=-1).amax(1) * FPS**2
        out[f"{name}_accel"] = acceleration
        out[f"{name}_body_pen"] = penetration(s, x, run.capsules, name, s.ignored)
        # Against every capsule but those overlapping at rest, so that contact which is off cannot read as clearance.
        out[f"{name}_proxy_pen"] = penetration(s, x, run.capsules, name, s.embedded)
    return out


def penetration(s: BoneSolver, x: Tensor, capsules: Tensor, name: str, ignored: Tensor) -> Tensor:
    """Deepest overlap [frame] (m) of one part's segments with the body capsules, beyond rest slack.

    ignored [segment, collider] marks the pairs left out.
    A segment with a pinned end counts only its free end's own depth."""
    mine = torch.tensor([k for k, group in enumerate(s.segment_group)
                         if part(group) == name and s.free[s.segment[k].long()].any()], dtype=torch.long)
    if not len(mine):
        return torch.zeros(len(x), dtype=x.dtype)
    ends = s.segment[mine].long()
    reach = s.segment_radius[mine][:, None] + s.p.margin - s.slack[mine]  # [segment, collider]
    pinned = ~s.free[ends]
    out = []
    for points, capsule in zip(x[:, ends].split(CHUNK), capsules.split(CHUNK)):
        axis = capsule[:, None, :, :6].unflatten(-1, (2, 3))
        gap = reach + capsule[:, None, :, 6]
        depth = gap - segment_distance(points[:, :, None], axis)  # [frame, segment, collider]
        for end in (0, 1):
            other = points[:, :, None, 1 - end]
            free_end = gap - segment_distance(torch.stack((other, other), -2), axis)
            depth = torch.where(pinned[:, end, None], torch.minimum(depth, free_end), depth)
        out.append(depth.masked_fill(ignored[mine], -torch.inf).amax((1, 2)))
    return torch.cat(out).clamp_min(0.0)


def movement_summary(run: BoneSimulation, start: int = 0) -> dict[str, float]:
    """How the cloth, tie and hair moved from frame `start` on, not only whether constraints held.

    Displacement is the distance from where a particle would be if it followed its source bone rigidly:
    for the skirt, the hem's motion relative to the hips."""
    k = max(0, start - run.frames.first)
    x, rigid = run.x[k:], run.rigid[k:]
    index = {name: i for i, name in enumerate(run.guides.names)}
    out: dict[str, float] = {}
    hems = {layer: [index[n] for c in range(SKIRT_COLS) if (n := f"{layer}6_{c}") in index] for layer in ("skirt", "panel")}
    moved = {layer: x[:, hem] - rigid[:, hem] for layer, hem in hems.items() if hem}
    for layer, d in moved.items():
        typical = torch.linalg.vector_norm(d, dim=-1).quantile(0.5, 1)
        out[f"{layer}_hem_displacement_mm"] = 1000 * float(typical.quantile(0.5))
        out[f"{layer}_hem_displacement_p95_mm"] = 1000 * float(typical.quantile(0.95))
        speed = torch.linalg.vector_norm(torch.diff(d, dim=0), dim=-1) * FPS
        out[f"{layer}_hem_speed_p95_m_s"] = float(speed.ravel().quantile(0.95)) if len(speed) else 0.0
        out |= _lattice_shape(layer, index, x, rigid)
    if len(moved) == 2:
        apart = torch.linalg.vector_norm(x[:, hems["panel"]] - x[:, hems["skirt"]], dim=-1)
        out["layer_separation_mm"] = 1000 * float(apart.ravel().quantile(0.5))
        a, b = (torch.diff(d, dim=0).ravel() for d in moved.values())
        out["layer_motion_similarity"] = float(a @ b / (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)).clamp_min(1e-12))
    tie = sorted((int(n[3:].split("_")[0]), i) for n, i in index.items() if n.startswith("tie") and n.endswith("_2"))
    if len(tie) > 2:
        knot, tip = tie[0][1], tie[-1][1]
        swing = _angle(x[:, tip] - x[:, knot], rigid[:, tip] - rigid[:, knot])
        out["tie_swing_median_deg"], out["tie_swing_p95_deg"] = float(swing.quantile(0.5)), float(swing.quantile(0.95))
    tips = [i for n, i in index.items() if n.endswith(".tail") and run.guides.group[i].startswith("hair")]
    if tips:
        out["hair_tip_deviation_mm"] = 1000 * float(torch.linalg.vector_norm(x[:, tips] - rigid[:, tips], dim=-1).ravel().quantile(0.5))
    return {name: round(value, 3) for name, value in out.items()}


def _lattice_shape(layer: str, index: dict[str, int], x: Tensor, rigid: Tensor) -> dict[str, float]:
    """How sharply the columns bend, and how many lattice quads turned inside out."""
    columns = [[index[n] for r in range(1, 7) if (n := f"{layer}{r}_{c}") in index] for c in range(SKIRT_COLS)]
    along = torch.diff(x[:, torch.tensor([c for c in columns if len(c) == 6])], dim=2)
    out = {f"{layer}_column_bend_p95_deg": float(_angle(along[:, :, :-1], along[:, :, 1:]).ravel().quantile(0.95))}
    quads = [(f"{layer}{r}_{c}", f"{layer}{r}_{(c + 1) % SKIRT_COLS}", f"{layer}{r + 1}_{c}") for r in range(1, 7) for c in range(SKIRT_COLS)]
    corner, right, below = torch.tensor([[index[n] for n in q] for q in quads if all(n in index for n in q)]).unbind(1)

    def normals(points: Tensor) -> Tensor:
        return torch.linalg.cross(points[:, right] - points[:, corner], points[:, below] - points[:, corner])

    out[f"{layer}_inverted_quads_max"] = float(((normals(x) * normals(rigid)).sum(-1) < 0).sum(1).max())
    return out


def _angle(a: Tensor, b: Tensor) -> Tensor:
    """Degrees between vectors [..., 3]."""
    size = torch.linalg.vector_norm(a, dim=-1) * torch.linalg.vector_norm(b, dim=-1)
    return torch.rad2deg(torch.arccos(((a * b).sum(-1) / size.clamp_min(1e-12)).clamp(-1, 1)))
