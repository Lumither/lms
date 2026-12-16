"""Linear blend skinning. Differentiable in weights, rest positions and bone matrices."""

from __future__ import annotations

import torch
from torch import Tensor

from lms.motion.rotations import blend_matrices
from lms.motion.surface_recording import SurfaceRecording


def skin_points(rest: Tensor, weights_index: Tensor, weights: Tensor, bones: Tensor) -> Tensor:
    """Skinned positions [..., point, 3] of rest points [point, 3], both in armature space.

    bones [..., bone, 3, 4] are skin matrices (posed @ rest^-1); leading dimensions batch poses.
    weights [point, 4] are normalised by their sum. The result has rest's dtype."""
    bones, weights = bones.to(rest.dtype), weights.to(rest.dtype)
    per_bone = bones[..., weights_index.long(), :, :]  # [..., point, 4, 3, 4]
    moved = (per_bone[..., :3] @ rest[:, None, :, None])[..., 0] + per_bone[..., 3]
    share = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
    return (moved * share[..., None]).sum(-2)


def to_world(points: Tensor, world: Tensor) -> Tensor:
    """Armature-space points [..., 3] through a 4x4 transform."""
    world = world.to(points.dtype)
    return points @ world[:3, :3].T + world[:3, 3]


class SkinMotion:
    """Skin matrices per recorded frame, and poses eased between the bind pose and a frame."""

    def __init__(self, skin: Tensor, frames: Tensor, pivots: Tensor) -> None:
        self.skin = skin  # [frame, bone, 3, 4] float32
        self.position_of = {int(f): k for k, f in enumerate(frames)}
        self.pivots = pivots  # [bone, 3] float64, see bone_pivots

    @classmethod
    def recorded(cls, surface: SurfaceRecording) -> SkinMotion:
        """The recorded motion, easing each bone about the vertices it moves."""
        return cls(surface.skin, surface.frames,
                   bone_pivots(surface.weights_index, surface.weights, surface.rest, surface.skin.shape[1]))

    def bones(self, frame: int | None, blend: float = 1.0) -> Tensor:
        """[bone, 3, 4] float32 at `frame`; blend < 1 eases from the bind pose, frame None is the bind pose."""
        if frame is None:
            return torch.eye(4, dtype=self.skin.dtype)[:3].expand(self.skin.shape[1], 3, 4)
        recorded = self.skin[self.position_of[frame]]
        return recorded if blend >= 1 else blend_matrices(recorded.double(), self.pivots, blend).to(self.skin.dtype)


def bone_pivots(weights_index: Tensor, weights: Tensor, rest: Tensor, bone_count: int) -> Tensor:
    """Weighted rest centroid [bone, 3] of the vertices each bone moves; the origin for a bone that moves none."""
    moment, total = rest.new_zeros(bone_count, 3), rest.new_zeros(bone_count)
    for bone, weight in zip(weights_index.long().unbind(1), weights.to(rest.dtype).unbind(1)):
        moment.index_add_(0, bone, weight[:, None] * rest)
        total.index_add_(0, bone, weight)
    return moment / total.clamp_min(1e-12)[:, None]
