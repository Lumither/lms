"""The skirt and transparent overlay as triangle-mesh cloth, driven by the recorded body.

The timeline: settle in the bind pose, reach the first frame, then follow the motion.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from lms.frames import Frames
from lms.motion.rig import RigMotion
from lms.motion.rotations import ease
from lms.motion.skinning import SkinMotion, skin_points, to_world
from lms.motion.surface_recording import SurfaceRecording
from lms.physics.cloth import MeshGarment
from lms.physics.cloth.mesh_solver import GarmentSolver
from lms.physics.cloth.sheets import Sheets, Shells, garment_sheets
from lms.physics.composition import Physics, RampFromBindPose
from lms.physics.contact import SkinnedMesh
from lms.physics.contact.body_queries import make_body_query
from lms.physics.contact.lower_body import LowerBody
from lms.physics.parameters import flatten


@dataclass
class GarmentRun:
    """A finished run. Tensors have one entry per recorded frame; positions are world metres."""

    sheets: Sheets
    shells: Shells
    solver: GarmentSolver  # at the last frame
    frames: Frames
    x: Tensor  # [frame, sheet vertex, 3]
    flags: Tensor  # [frame, sheet vertex]: bit 1 body contact, bit 2 cloth contact
    stats: Tensor  # [frame, 8] native counters, see csrc/garment.cpp
    seconds: Tensor  # [frame] solver time
    init_seconds: float


@dataclass
class BodyPose:
    """Everything the garment follows at one instant."""

    pins: Tensor  # [sheet vertex, 3]; only pinned vertices are read
    body: Tensor  # [body vertex, 3]
    query: Any  # the selected BodyQuery's state, None without one


def simulate_garment(physics: Physics[MeshGarment], motion: RigMotion, surface: SurfaceRecording, simulated: Frames,
                     record_from: int | None = None, progress: Callable[[int, int], None] | None = None) -> GarmentRun:
    """Follow the motion over `simulated`, returning frames from record_from (default: all).

    With RampFromBindPose the body eases from the bind pose into the first frame over extra steps,
    which are never returned.
    Otherwise the cloth starts rigidly in the bind shape and settles on the first pose.
    Raises FloatingPointError naming the frame if the state stops being finite."""
    garment, start, settle = physics.garment, physics.solver.start, physics.solver.settle
    sheets, shells = garment_sheets(surface, {"skirt": garment.skirt_levels, "overlay": garment.overlay_levels}, garment.waistband)
    solver = GarmentSolver(sheets, flatten(physics))
    body = LowerBody(surface)
    skin = SkinMotion.recorded(surface)
    pinned = torch.nonzero(sheets.pinned)[:, 0]
    query = make_body_query(garment.body_contact, physics.contact, motion, surface)
    if query is not None:
        solver.collide_with_query(query.query)
    elif isinstance(garment.body_contact, SkinnedMesh):
        solver.collide_with_body(body)

    def pose_at(frame: int | None, blend: float = 1.0) -> BodyPose:
        bones = skin.bones(frame, blend)
        pins = sheets.rest.clone()
        pins[pinned] = to_world(skin_points(sheets.rest_armature[pinned], sheets.pin_bones[pinned], sheets.pin_weights[pinned], bones),
                                surface.world)
        return BodyPose(pins, body.at(bones), query.state_at(frame, blend) if query is not None else None)

    def step(start: BodyPose, end: BodyPose) -> Tensor:
        if query is not None:
            query.set_interval(start.query, end.query)
        return solver.step((start.pins, end.pins), (start.body, end.body))

    began = time.perf_counter()
    bind_pose = pose_at(None)
    solver.x[:], solver.v[:] = sheets.rest, 0
    for _ in range(settle):
        step(bind_pose, bind_pose)
    if isinstance(start, RampFromBindPose):
        previous = bind_pose
        for i in range(1, start.frames + 1):
            current = pose_at(simulated.first, ease(i / start.frames))
            step(previous, current)
            previous = current
    else:
        previous = pose_at(simulated.first)
        for _ in range(settle):
            step(previous, previous)
    init_seconds = time.perf_counter() - began

    recorded = Frames(simulated.first if record_from is None else record_from, simulated.last)
    count = len(recorded)
    x, flags = torch.zeros(count, *solver.x.shape, dtype=solver.x.dtype), torch.zeros(count, len(solver.flag), dtype=torch.int32)
    stats, seconds = torch.zeros(count, 8, dtype=solver.x.dtype), torch.zeros(count, dtype=solver.x.dtype)

    def record(frame: int, counters: Tensor, elapsed: float) -> None:
        k = frame - recorded.first
        if k >= 0:
            x[k], flags[k], stats[k], seconds[k] = solver.x, solver.flag, counters, elapsed

    record(simulated.first, solver.stats, 0.0)
    for frame in range(simulated.first + 1, simulated.last + 1):
        current = pose_at(frame)
        began = time.perf_counter()
        try:
            counters = step(previous, current)
        except FloatingPointError as error:
            raise FloatingPointError(f"{error} at frame {frame}; frame {frame - 1} was the last valid one") from None
        record(frame, counters, time.perf_counter() - began)
        previous = current
        k = frame - simulated.first
        if progress is not None and k % 30 == 0:
            progress(k, len(simulated) - 1)
    return GarmentRun(sheets, shells, solver, recorded, x, flags, stats, seconds, init_seconds)


def playback_arrays(run: GarmentRun, surface: SurfaceRecording) -> dict[str, Any]:
    """The garment part of a cache: sheet positions per frame and how to draw them.

    Positions are float16 offsets from a per-frame origin (about 0.2 mm resolution)."""
    sheets, shells = run.sheets, run.shells
    origin = run.x.mean(1).float()
    return dict(garment_x=(run.x - origin[:, None]).half(), garment_origin=origin, garment_tri=sheets.tri,
                garment_embed_tri=shells.embedding.tri, garment_embed_bary=shells.embedding.bary.float(),
                garment_embed_offset=shells.embedding.offset.float(), garment_render_tri=shells.tri, garment_render_material=shells.material,
                garment_render_source=shells.source, garment_render_corner_bary=shells.corner_bary.float(),
                garment_materials=surface.materials, garment_mask_vertices=shells.hidden, garment_stats=run.stats.float(),
                garment_contact=(run.flags & 1).sum(1).int(), garment_world=surface.world)
