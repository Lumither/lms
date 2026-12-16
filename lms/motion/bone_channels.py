"""Local rotation and location of every bone that simulated particles drive."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from lms.motion.rig import RigData
from lms.motion.rotations import aimed_frames, continuous, matrix_quaternions, quaternion_matrices, transport


class DrivenBone(NamedTuple):
    """A bone that points from one particle to the next."""

    bone: str
    head: int  # particle the bone's head sits on
    tail: int  # particle it aims at
    lateral: tuple[int, int] | None  # particles whose difference fixes the roll; None uses the parent's
    group: str  # part it belongs to: skirt, panel, tie or hair


class SegmentRotations(NamedTuple):
    """Material frames of simulated rod segments, world quaternions (w, x, y, z)."""

    ends: Tensor  # [segment, 2] particles
    rest: Tensor  # [segment, 4]
    recorded: Tensor  # [frame, segment, 4]


def bone_channels(rig: RigData, driven: Sequence[DrivenBone], guide_rest: Tensor, positions: Tensor, poses: Tensor,
                  pose_columns: Mapping[str, int], segments: SegmentRotations | None, roll: str = "frame"
                  ) -> tuple[Tensor, Tensor]:
    """Bone-local quaternions [frame, driven, 4] and locations [frame, driven, 3], in the order of `driven`.

    positions [frame, particle, 3] are world metres; guide_rest [particle, 3] is the bind pose in armature space;
    poses [frame, bone, 4, 4] are armature-space motion, with the undriven parents in pose_columns.

    A rotation aims the bone from its head particle to the next one. Its roll comes from `roll`:
    "project" projects the parent's lateral axis,
    "transport" applies the smallest rotation from the parent's aim,
    "frame" takes the simulated rod segment between the same two particles, twist included, and else projects.
    The location then puts the head exactly on its particle, so length errors never accumulate along a chain."""
    scale = torch.linalg.det(rig.world[:3, :3]).abs() ** (1 / 3)
    world_rotation = rig.world[:3, :3] / scale
    use_segments = roll == "frame" and segments is not None and len(segments.ends) > 0
    rod_of = {tuple(ends): e for e, ends in enumerate(segments.ends.tolist())} if use_segments and segments is not None else {}
    to_armature = torch.linalg.inv(rig.world)
    local = positions @ to_armature[:3, :3].T + to_armature[:3, 3]
    rotation: dict[str, Tensor] = {}  # armature-space rotation from the bind pose, [frame, 3, 3]
    head: dict[str, Tensor] = {}
    channels: dict[str, tuple[Tensor, Tensor]] = {}
    for name, h, t, lateral, _ in sorted(driven, key=lambda b: rig.depth(b.bone)):
        bone = rig.bone_matrix(name)[:3, :3]
        rest_aim, aim = guide_rest[t] - guide_rest[h], local[:, t] - local[:, h]
        parent = rig.bone_parent(name)
        assert parent is not None
        if parent not in rotation:
            pose = poses[:, pose_columns[parent]]
            rotation[parent] = pose[:, :3, :3] / torch.linalg.vector_norm(pose[:, :3, 0], dim=-1)[:, None, None]
            head[parent] = pose[:, :3, :3] @ rig.bone_head(parent) + pose[:, :3, 3]
        turned = rotation[parent]
        if lateral is None:
            rest_side, side = bone[:, 0], turned @ bone[:, 0]
        else:
            a, b = lateral
            rest_side, side = guide_rest[b] - guide_rest[a], local[:, b] - local[:, a]
        rod = rod_of.get((h, t))
        if rod is not None:
            assert segments is not None
            world_turn = quaternion_matrices(segments.recorded[:, rod]) @ quaternion_matrices(segments.rest[rod]).T
            rotation[name] = world_rotation.T @ world_turn @ world_rotation
        elif roll == "transport" and lateral is None:
            parent_aim = turned @ (rest_aim / torch.linalg.vector_norm(rest_aim))
            rotation[name] = transport(parent_aim, aim / torch.linalg.vector_norm(aim, dim=-1, keepdim=True)) @ turned
        else:
            rotation[name] = aimed_frames(aim, side) @ aimed_frames(rest_aim, rest_side).T
        head[name] = local[:, h]
        channel = continuous(matrix_quaternions(bone.T @ torch.linalg.inv(turned) @ rotation[name] @ bone))
        offset = rig.bone_head(name) - rig.bone_head(parent)
        moved = (turned.mT @ (head[name] - head[parent])[..., None])[..., 0] - offset
        channels[name] = channel, moved @ bone
    return tuple(torch.stack([channels[b.bone][k] for b in driven], 1) for k in (0, 1))  # type: ignore[return-value]
