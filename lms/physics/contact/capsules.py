"""Capsules fitted to the character, one per PMX collider."""

from __future__ import annotations

import torch
from torch import Tensor

from lms.assets import YYB_RIG
from lms.motion.rig import Collider, RigData
from lms.motion.surface_recording import SurfaceRecording

FEWEST_VERTICES = 20  # a collider whose region is smaller keeps its PMX shape


def fit_proxies(recording: SurfaceRecording, rig: RigData, colliders: list[Collider], percentile: float = 50.0,
                sleeves: bool = False) -> list[Collider]:
    """Capsules fitted to the character surface, each on its PMX collider's bone.

    Axis: the bone, head to tail, in the bind pose.
    Extent: the 5th to 95th percentile of the region's vertices along the axis.
    Radius: a percentile, by default the median, of their distance from the axis.
    The region is the vertices whose dominant bone is the collider's bone, or its D deform twin for legs;
    the oversized auxiliary hip sphere (下半身辅) takes the hip region.
    Group and mask are kept, so PMX collision rules still apply.

    sleeves adds a capsule per big sleeve, which the PMX has none for."""
    surface = torch.unique(recording.tris[recording.collide]).long()
    dominant = dominant_bone(recording)
    fitted = []
    for collider in colliders:
        bone = rig.jname(collider.bone).removesuffix("辅")
        region = surface[torch.isin(dominant[surface], _bones(recording, lambda name: _owns(bone, name)))]
        if len(region) < FEWEST_VERTICES:
            fitted.append(collider)
            continue
        head = rig.bone_head(collider.bone)
        offsets = recording.rest[region] - head
        axis = _unit(rig.bone_tail(collider.bone) - head)
        if bone.endswith("手首"):
            # The wrist bone is short; the hand extends along its vertices' principal direction.
            centre = offsets.mean(0)
            axis = torch.linalg.svd(offsets - centre, full_matrices=False).Vh[0]
            axis = axis if axis @ centre > 0 else -axis
        start, end, radius = _capsule(offsets, axis, percentile)
        hint = torch.tensor([1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0], dtype=torch.float64)
        rest = _capsule_frame(head + (start + end) / 2, axis, hint, collider.axis)
        fitted.append(Collider(collider.name, collider.bone, rest, radius, float(torch.linalg.vector_norm(end - start)) / 2,
                               collider.axis, collider.group, collider.mask))
    return fitted + ([_sleeve(recording, rig, side, dominant, percentile) for side in "右左"] if sleeves else [])


def _owns(bone: str, name: str) -> bool:
    """Whether vertices dominated by the bone `name` belong to the collider on `bone`.
    Arms are mostly weighted to their twist bones (腕捩, 手捩), legs to their D chain; a hand is the palm and the fingers."""
    side = bone[:1] if bone[:1] in "右左" else ""
    if bone.endswith("手首"):
        return name == bone or (name.startswith(side) and "指" in name)
    if bone.endswith("腕"):
        return name.startswith(bone)
    if bone.endswith("ひじ"):
        return name == bone or name.startswith(side + "手捩")
    return name in (bone, bone + "D")


def _sleeve(recording: SurfaceRecording, rig: RigData, side: str, dominant: Tensor, percentile: float) -> Collider:
    """The big sleeves hang on helper bones (右x, 右x2) that follow the elbow rigidly:
    a capsule on the elbow bone, fitted to the sleeve shell along the forearm."""
    shell = recording.tris[recording.in_material(*YYB_RIG.sleeve_materials)].long()
    on_side = torch.isin(dominant[shell[:, 0]], _bones(recording, lambda name: name[0] == side))
    elbow = rig.J[f"{side}ひじ"]
    head = rig.bone_head(elbow)
    axis = _unit(rig.bone_head(rig.J[f"{side}手首"]) - head)
    start, end, radius = _capsule(recording.rest[torch.unique(shell[on_side])] - head, axis, max(percentile, 90.0))
    rest = _capsule_frame(head + (start + end) / 2, axis, torch.tensor([1.0, 0, 0], dtype=torch.float64), 1)
    # Group 14 with the wrists: the PMX skirt ignores the hands, and so the sleeves around them.
    return Collider(f"sleeve_{side}", elbow, rest, radius, float(torch.linalg.vector_norm(end - start)) / 2, 1, 14, 1 << 9)


def dominant_bone(recording: SurfaceRecording) -> Tensor:
    """[vertex] the bone with the largest weight."""
    return recording.weights_index.gather(1, recording.weights.argmax(1, keepdim=True))[:, 0].long()


def _bones(recording: SurfaceRecording, belongs) -> Tensor:
    return torch.tensor([k for k, name in enumerate(recording.bones_j) if belongs(name)], dtype=torch.long)


def _unit(v: Tensor) -> Tensor:
    return v / torch.linalg.vector_norm(v)


def _capsule(offsets: Tensor, axis: Tensor, percentile: float) -> tuple[Tensor, Tensor, float]:
    """Axis ends and radius of a capsule around offsets from a bone's head.
    Its ends stay inside the vertex extent: the hemispheres cover the rest."""
    along = offsets @ axis
    low, high = torch.quantile(along, torch.tensor([0.05, 0.95], dtype=torch.float64)).tolist()
    radius = float(torch.quantile(torch.linalg.vector_norm(offsets - along[:, None] * axis, dim=1), percentile / 100))
    middle = (low + high) / 2
    return axis * min(low + radius, middle), axis * max(high - radius, middle), radius


def _capsule_frame(centre: Tensor, axis: Tensor, hint: Tensor, local_axis: int) -> Tensor:
    """A right-handed 4x4 frame at `centre` whose local_axis points along `axis`."""
    u = _unit(torch.linalg.cross(axis, hint))
    frame = torch.eye(4, dtype=torch.float64)
    frame[:3, local_axis] = axis
    frame[:3, (local_axis + 1) % 3] = u
    frame[:3, (local_axis + 2) % 3] = torch.linalg.cross(axis, u)
    frame[:3, 3] = centre
    return frame
