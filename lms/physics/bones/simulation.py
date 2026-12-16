"""Hair, tie and lattice skirt over a range of recorded frames.

The timeline: compensate for gravity in the bind pose, reach the first frame's pose, then follow the motion.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor

from lms.frames import Frames
from lms.motion.bone_channels import SegmentRotations, bone_channels
from lms.motion.rig import Collider, RigData, RigMotion
from lms.motion.rotations import blend_matrices, ease
from lms.physics.bones import compensation
from lms.physics.bones.construction import build_guides
from lms.physics.bones.solver import BoneSolver, RigTargets
from lms.physics.contact.capsules import fit_proxies
from lms.physics.contact.character_surface import CharacterSurface
from lms.physics.guides import Guides
from lms.physics.parameters import Params

CHUNK = 256  # frames whose targets are computed together


@dataclass
class BoneSimulation:
    """A finished run. Tensors have one entry per recorded frame; positions are world metres."""

    guides: Guides
    solver: BoneSolver  # at the last frame
    frames: Frames
    x: Tensor  # [frame, particle, 3]
    orientations: Tensor  # [frame, rod segment, 4] world quaternions
    capsules: Tensor  # [frame, collider, 7]
    rigid: Tensor  # [frame, particle, 3] had every particle followed its source bone rigidly
    stats: Tensor  # [frame, 4] native counters
    step_seconds: Tensor  # [frame] solver time, 0 for the first
    compensation: dict[str, Tensor]  # reusable for identical settings; empty if none was asked for
    checkpoints: dict[int, dict[str, Tensor]] = field(default_factory=dict)  # frame -> BoneSolver.state()

    def channels(self, motion: RigMotion, roll: str) -> tuple[Tensor, Tensor]:
        """Local rotation and location of every driven bone, see motion.bone_channels."""
        s = self.solver
        segments = (SegmentRotations(s.tree.body_end, s.tree.body_rest_q, self.orientations) if len(s.tree.body_end)
                    else SegmentRotations(s.rods.rod, s.rods.rod_rest_q, self.orientations))
        return bone_channels(motion.rig, self.guides.bones, torch.stack(self.guides.rest), self.x, motion.poses(self.frames),
                             motion.columns, segments, roll)


def new_solver(rig: RigData, settings: Params, surface: CharacterSurface | None = None,
               colliders: Sequence[Collider] | None = None) -> BoneSolver:
    """A solver at rest in the bind pose, with the colliders and surface the settings ask for."""
    if settings.contact != "pmx" and surface is None:
        raise ValueError(f"contact={settings.contact} needs the character surface recording")
    if colliders is None:
        fitted = settings.contact in ("fitted", "hybrid")
        colliders = fit_proxies(surface.recording, rig, rig.colliders, settings.contact_fit, settings.contact_sleeves) \
            if fitted and surface is not None else rig.colliders
    solver = BoneSolver(build_guides(rig, settings), colliders, rig, settings)
    if settings.contact in ("mesh", "hybrid") and surface is not None:
        solver.attach_surface(surface)
    return solver


def simulate_bones(settings: Params, motion: RigMotion, simulated: Frames, *, surface: CharacterSurface | None = None,
                   record_from: int | None = None, start_state: dict[str, Tensor] | None = None, checkpoint_every: int = 0,
                   compensation: dict[str, Tensor] | None = None, log: Callable[[str], None] = lambda _: None,
                   progress: Callable[[int, int], None] | None = None) -> BoneSimulation:
    """Simulate a range of frames, returning those from record_from on (default: all).

    surface is needed by every contact mode but "pmx".
    start_state (init = checkpoint) is a saved BoneSolver.state() at the first frame and replaces the settling.
    checkpoint_every > 0 saves the state at each frame divisible by it.
    compensation is an earlier run's result for the same settings; it only saves time."""
    solver = new_solver(motion.rig, settings, surface)
    compensation = _compensate(solver, settings, compensation, log)
    targets = _targets(solver, motion, simulated)
    current, moving_surface = next(targets), solver.surface_at(simulated.first)
    if start_state is not None:
        _continue_from(solver, current, start_state, log)
    elif settings.init == "checkpoint":
        raise ValueError("init=checkpoint needs a reference checkpoint (lms.engine.bake finds it)")
    elif settings.init == "ramp":
        _ease_into(solver, motion, simulated.first, current, moving_surface)
    else:
        solver.place(current)
        for _ in range(settings.settle):
            solver.step(current, current, _pair(moving_surface, moving_surface))

    recorded = Frames(simulated.first if record_from is None else record_from, simulated.last)
    count = len(recorded)
    x = torch.zeros(count, *solver.x.shape, dtype=solver.x.dtype)
    orientations = torch.zeros(count, *solver.segment_orientations().shape, dtype=solver.x.dtype)
    capsules = torch.zeros(count, *current.capsules.shape, dtype=solver.x.dtype)
    rigid, stats, seconds = torch.zeros_like(x), torch.zeros(count, 4, dtype=solver.x.dtype), torch.zeros(count, dtype=solver.x.dtype)
    checkpoints: dict[int, dict[str, Tensor]] = {}

    def record(frame: int, targets: RigTargets, counters: Tensor, elapsed: float) -> None:
        if checkpoint_every and frame % checkpoint_every == 0:
            checkpoints[frame] = solver.state()
        k = frame - recorded.first
        if k >= 0:
            x[k], orientations[k], capsules[k], rigid[k] = solver.x, solver.segment_orientations(), targets.capsules, targets.anchors
            stats[k], seconds[k] = counters, elapsed

    record(simulated.first, current, torch.zeros(4, dtype=x.dtype), 0.0)
    last = len(simulated) - 1
    for k, (frame, following) in enumerate(zip(range(simulated.first + 1, simulated.last + 1), targets), 1):
        next_surface = solver.surface_at(frame)
        began = time.perf_counter()
        counters = solver.step(current, following, _pair(moving_surface, next_surface))
        record(frame, following, counters, time.perf_counter() - began)
        if progress is not None and (k % 30 == 0 or k == last):
            progress(k, last)
        current, moving_surface = following, next_surface
    return BoneSimulation(solver.g, solver, recorded, x, orientations, capsules, rigid, stats, seconds, compensation, checkpoints)


def _compensate(solver: BoneSolver, settings: Params, known: dict[str, Tensor] | None, log: Callable[[str], None]) -> dict[str, Tensor]:
    if not settings.compensate:
        return {}
    bind_pose = solver.bind_targets()
    if known is not None:
        compensation.reuse(solver, bind_pose, known)
        log("xpbd      rest compensation: reused")
        return known
    result, errors = compensation.compensate(solver, bind_pose, settings.compensate)
    log(f"xpbd      rest compensation: max sag {', '.join(f'{1000 * e:.1f}' for e in errors)} mm")
    return result


def _targets(solver: BoneSolver, motion: RigMotion, frames: Frames) -> Iterator[RigTargets]:
    """One RigTargets per frame."""
    for poses in motion.poses(frames).split(CHUNK):
        chunk = solver.targets(poses, motion.columns)
        yield from (chunk.at(k) for k in range(len(poses)))


def _ease_into(solver: BoneSolver, motion: RigMotion, frame: int, target: RigTargets, target_surface: Tensor | None) -> None:
    """Settle in the bind pose, where no body part intersects the garment,
    then ease the whole rig into the first pose over init_frames steps that are never recorded."""
    bind_pose, bind_surface = solver.bind_targets(), solver.surface_at(None)
    solver.place(bind_pose)
    for _ in range(solver.p.settle):
        solver.step(bind_pose, bind_pose, _pair(bind_surface, bind_surface))
    steps = max(1, solver.p.init_frames)
    heads = torch.stack([motion.rig.bone_head(b) for b in motion.bones])
    blends = torch.tensor([ease(i / steps) for i in range(1, steps)], dtype=heads.dtype)
    poses = blend_matrices(motion.poses(Frames(frame, frame)), heads, blends[:, None])
    eased = solver.targets(poses, motion.columns)
    previous, previous_surface = bind_pose, bind_surface
    for k, blend in enumerate(blends.tolist()):
        current, surface = eased.at(k), solver.surface_at(frame, blend)
        solver.step(previous, current, _pair(previous_surface, surface))
        previous, previous_surface = current, surface
    solver.step(previous, target, _pair(previous_surface, target_surface))


def _continue_from(solver: BoneSolver, current: RigTargets, state: dict[str, Tensor], log: Callable[[str], None]) -> None:
    """Restore a checkpoint. Parts whose arrays do not fit this configuration start rigidly on the pose."""
    skipped = solver.restore(state, exact=False)
    if not skipped:
        return
    log(f"init      checkpoint: no compatible {', '.join(skipped)}; those start rigidly on the pose")
    restored = solver.state()
    solver.place(current)
    placed = solver.state()
    solver.restore({name: (placed if name in skipped else restored)[name] for name in solver.STATE})


def _pair(start: Tensor | None, end: Tensor | None) -> tuple[Tensor, Tensor] | None:
    return None if start is None or end is None else (start, end)
