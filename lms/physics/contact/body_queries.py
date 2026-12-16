"""What the garment solver collides with, behind one interface.

The exact skinned surface runs inside the native solver instead, see GarmentSolver.collide_with_body.
"""

from __future__ import annotations

from typing import Any, Protocol

import torch
from torch import Tensor

from lms.frames import Frames
from lms.motion.rig import RigMotion
from lms.motion.rotations import blend_matrices
from lms.motion.surface_recording import SurfaceRecording
from lms.physics.contact import BodyContact, BoneContact, Capsules, FittedCapsules, GridSDF, HybridContact, NeuralSDF, SkinnedMesh
from lms.physics.contact.capsules import fit_proxies


class BodyQuery(Protocol):
    """A moving body sampled at arbitrary world points.

    The solver asks for a state per animation frame, sets the frame interval, then queries fractions of it.
    States are opaque to the caller."""

    def state_at(self, frame: int | None, blend: float = 1.0) -> Any:
        """The body at a recorded frame; blend < 1 eases from the bind pose, None is the bind pose."""

    def set_interval(self, start: Any, end: Any) -> None: ...

    def query(self, start_fraction: float, end_fraction: float, points: Tensor) -> Tensor:
        """[n, 7] float64 for world points [n, 3] at end_fraction of the interval: signed distance (m, negative inside),
        outward unit normal, and how far the nearest surface moved since start_fraction (m)."""
        ...


class CapsuleQuery:
    """The capsules fitted to the body surface, as the bone lattice uses them.
    A state is [capsule, 7]: both axis ends in world space, then the radius (m)."""

    def __init__(self, contact: BoneContact, motion: RigMotion, surface: SurfaceRecording) -> None:
        assert isinstance(contact, FittedCapsules | HybridContact)  # Physics refuses anything else
        rig = motion.rig
        self.motion, self.world = motion, rig.world
        capsules = fit_proxies(surface, rig, rig.colliders, contact.percentile, contact.sleeves)
        self.columns = [motion.columns[c.bone] for c in capsules]
        self.heads = torch.stack([rig.bone_head(c.bone) for c in capsules])
        half = torch.zeros(len(capsules), 3, dtype=torch.float64)
        for k, c in enumerate(capsules):
            half[k, c.axis] = c.half
        rest = torch.stack([c.rest for c in capsules])
        self.ends = torch.stack([(rest[:, :3, :3] @ (sign * half)[..., None])[..., 0] + rest[:, :3, 3] for sign in (-1, 1)])
        scale = torch.linalg.vector_norm(rig.world[:3, 0])
        self.radius = torch.tensor([c.radius for c in capsules], dtype=torch.float64) * scale
        self.start = self.end = torch.zeros(len(capsules), 7, dtype=torch.float64)

    def state_at(self, frame: int | None, blend: float = 1.0) -> Tensor:
        pose = torch.eye(4, dtype=torch.float64).expand(len(self.columns), 4, 4)
        if frame is not None:
            pose = self.motion.poses(Frames(frame, frame))[0, self.columns]
            if blend < 1:
                pose = blend_matrices(pose, self.heads, blend)
        placed = self.world @ pose
        ends = (placed[:, :3, :3] @ self.ends[..., None])[..., 0] + placed[:, :3, 3]
        return torch.cat((*ends, self.radius[:, None]), 1)

    def set_interval(self, start: Tensor, end: Tensor) -> None:
        self.start, self.end = start, end

    def query(self, start_fraction: float, end_fraction: float, points: Tensor) -> Tensor:
        a, b, radius = torch.lerp(self.start, self.end, end_fraction).split((3, 3, 1), 1)
        axis = b - a
        along = ((points[:, None] - a) * axis).sum(-1) / (axis * axis).sum(1).clamp_min(1e-18)  # [point, capsule]
        along = along.clamp(0, 1)[..., None]
        foot = a + along * axis
        away = points[:, None] - foot
        distance = torch.linalg.vector_norm(away, dim=-1)
        nearest = (distance - radius[:, 0]).argmin(1)
        each = torch.arange(len(points))
        before_a, before_b, _ = torch.lerp(self.start, self.end, start_fraction).split((3, 3, 1), 1)
        foot_before = before_a[nearest] + along[each, nearest] * (before_b - before_a)[nearest]
        d = distance[each, nearest][:, None]
        return torch.cat((d - radius[nearest], away[each, nearest] / d.clamp_min(1e-12), foot[each, nearest] - foot_before), 1)


def make_body_query(body: BodyContact | None, capsules: BoneContact, motion: RigMotion, surface: SurfaceRecording) -> BodyQuery | None:
    """The query a garment collides with. None for SkinnedMesh, which the native solver handles itself, and for no contact.
    capsules says how those of Capsules are fitted."""
    match body:
        case Capsules():
            return CapsuleQuery(capsules, motion, surface)
        case GridSDF():
            from lms.physics.contact.body_fields import GridField

            return GridField(surface)
        case NeuralSDF():
            from lms.physics.contact.body_fields import NeuralField

            return NeuralField(surface)
        case SkinnedMesh() | None:
            return None
