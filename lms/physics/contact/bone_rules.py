"""Which collisions a simulation allows, decided once from the bind pose.

Parts that overlap at rest are authored that way.
Deep overlap disables the pair; shallow overlap becomes slack, which contact may keep but not deepen.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from lms.geometry import segment_distance
from lms.motion.rig import Collider, RigData
from lms.motion.skinning import to_world
from lms.physics.contact.character_surface import CharacterSurface
from lms.physics.guides import part
from lms.physics.parameters import Params


@dataclass(frozen=True)
class GuideSegments:
    """The colliding segments of the guides in the bind pose, world metres."""

    ends: Tensor  # [segment, 2] particles
    radius: Tensor  # [segment]
    group: list[str]
    rest: Tensor  # [segment, 2, 3]
    names: list[str]  # of all particles

    def where(self, belongs: Callable[[str], bool]) -> Tensor:
        """[segment] bool by group name."""
        return torch.tensor([belongs(g) for g in self.group], dtype=torch.bool)

    def of(self, *parts: str) -> Tensor:
        return self.where(lambda g: part(g) in parts)


@dataclass(frozen=True)
class CapsuleRules:
    ignored: Tensor  # [segment, collider] bool: never touch
    embedded: Tensor  # [segment, collider] bool: the subset a segment starts inside of
    slack: Tensor  # [segment, collider] metres of overlap allowed


def capsule_rules(segments: GuideSegments, capsules: Tensor, colliders: list[Collider], bodies: dict[str, dict[str, Any]],
                  p: Params) -> CapsuleRules:
    """capsules [collider, 7] are both axis ends and the radius in the bind pose, world metres.
    bodies are the PMX rigid bodies by bone, whose collision groups some settings follow."""
    distance = segment_distance(segments.rest[:, None], capsules[None, :, :6].unflatten(-1, (2, 3)))
    overlap = segments.radius[:, None] + capsules[:, 6] + p.margin - distance
    embedded = (distance - capsules[:, 6] < -0.01) | (overlap > p.embedded)
    ignored = embedded.clone()
    group, mask = (torch.tensor([getattr(c, name) for c in colliders], dtype=torch.long) for name in ("group", "mask"))

    def follow_pmx_groups(k: int, body: dict[str, Any] | None) -> None:
        if body is not None:
            ignored[k] |= ((body["mask"] >> group) & 1 | (mask >> body["group"]) & 1).bool()

    if p.cloth_pmx_masks:
        for k in range(len(segments.ends)):
            follow_pmx_groups(k, _cloth_body(segments, k, bodies))
    if p.tie_chest:
        tie = segments.of("tie")
        for c, collider in enumerate(colliders):
            if bodies.get(collider.bone, {}).get("group") == 0 and collider.bone.startswith("上半身2"):
                ignored[tie, c] = embedded[tie, c]
    hair = segments.of("hair")
    if not p.hair_body:
        ignored[hair] = True
    elif p.hair_pmx_masks:
        for k in torch.nonzero(hair)[:, 0].tolist():
            follow_pmx_groups(k, bodies.get(segments.names[int(segments.ends[k, 0])]))
    return CapsuleRules(ignored, embedded, overlap.clamp_min(0.0))


def _cloth_body(segments: GuideSegments, k: int, bodies: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """The PMX rigid body whose collision rules a cloth segment inherits.

    All skirt bodies share one group and mask.
    A tie segment from row r-1 to row r spans bone D<r> and takes that bone's body;
    D9 is an end marker without one, so its segment falls back to the last body above it."""
    kind = segments.group[k]
    if kind in ("skirt", "panel"):
        return next((b for name, b in bodies.items() if name.startswith("スカート")), None)
    if kind != "tie":
        return None
    row = int(segments.names[int(segments.ends[k, 1])][3:].split("_")[0])
    for r in range(row, 0, -1):
        body = bodies.get(f"D{r}")
        if body is not None:
            return body
    return None


def guide_pairs(segments: GuideSegments, p: Params) -> Tensor:
    """Segment pairs [n, 2] int32, first < second, that may collide:
    within a cloth layer, between hair strands, hair against cloth.
    Pairs that share a particle, or lie close together at rest, are left out."""
    rest, ends, radius = segments.rest, segments.ends, segments.radius
    hair, cloth = segments.of("hair"), segments.of("skirt", "panel")
    key = {g: k for k, g in enumerate(dict.fromkeys(segments.group))}
    group = torch.tensor([key[g] for g in segments.group])
    side = torch.tensor([ord(g[4:5] or " ") for g in segments.group])  # of hair: the letter after "hair"
    middle = rest.mean(1)
    length = torch.linalg.vector_norm(rest[:, 1] - rest[:, 0], dim=1)
    pairs = []
    for a in range(len(rest)):  # one row at a time: the full table would be large
        b = torch.arange(a + 1, len(rest))
        if cloth[a]:
            allowed = (group[b] == group[a]) | (hair[b] & p.hair_cloth)
        elif hair[a]:
            other = {"strands": group[b] != group[a], "sides": side[b] != side[a], "off": torch.zeros(len(b), dtype=torch.bool)}
            allowed = (hair[b] & other[p.hair_self]) | (cloth[b] & p.hair_cloth)
        else:
            continue
        b = b[allowed & ~(ends[b][:, :, None] == ends[a]).any(-1).any(-1)]
        gap = radius[a] + radius[b]
        distance = segment_distance(rest[a], rest[b])
        same_part = (cloth[b] & (group[b] == group[a])) | (hair[b] & hair[a])
        spaced = torch.linalg.vector_norm(middle[b] - middle[a], dim=1) > 2.5 * torch.maximum(length[a], length[b])
        b = b[(distance > 1.3 * gap + 0.005) & (~same_part | spaced)]
        pairs.append(torch.stack((torch.full_like(b, a), b), 1))
    return torch.cat(pairs).int() if pairs else torch.zeros(0, 2, dtype=torch.int32)


# Regions each part ignores on the character surface, after the PMX intent:
# the tail trunk lets the hands through, strands ignore the scalp, the skirt ignores the hands.
SURFACE_IGNORES = {"hairZ": ("head", "hand", "finger"), "hair": ("head",), "skirt": ("head", "hand", "finger"),
                   "panel": ("head", "hand", "finger"), "tie": ()}
# contact=hybrid: broad body areas use the surface, and the capsules of these bones give way to it.
# Limbs, hands and head keep their capsules, which always push a segment out radially;
# an open limb surface can trap it inside.
HYBRID_REGIONS = ("torso", "hips", "neck", "shoulder")
HYBRID_BONES = ("上半身", "下半身")


@dataclass(frozen=True)
class SurfaceRules:
    """How guide segments treat the animated character surface."""

    thickness: Tensor  # [segment] metres
    ignored: Tensor  # [segment, region] bool: never touch
    slack: Tensor  # [segment, region] metres
    sided: Tensor  # [triangle] int32: 1 one-sided outward, 2 two-sided, 0 ignored
    rest: Tensor  # [vertex, 3] bind pose, world metres


def surface_rules(segments: GuideSegments, surface: CharacterSurface, rig: RigData, p: Params) -> SurfaceRules:
    """Moves `surface` to the bind pose to measure rest overlap."""
    rest_world = to_world(surface.rest, rig.world)
    surface.move(rest_world)
    regions = surface.regions
    count = len(segments.ends)
    thickness = torch.zeros(count, dtype=torch.float64)
    ignored = torch.zeros(count, len(regions), dtype=torch.bool)
    slack = torch.zeros(count, len(regions), dtype=torch.float64)
    for k, group in enumerate(segments.group):
        kind = "hairZ" if group.startswith("hair") and group.endswith("Z") else part(group)
        thickness[k] = {"hair": p.hair_thickness, "hairZ": p.hair_thickness, "tie": p.tie_radius}.get(kind, p.cloth_thickness)
        for name in SURFACE_IGNORES.get(kind, ()):
            if name in regions:
                ignored[k, regions.index(name)] = True
    sided = _triangle_sides(surface, rig)
    if not p.surface_inner:
        sided[sided == 0] = 2
    for k, (a, b) in enumerate(segments.rest):
        reach = float(thickness[k]) + p.margin
        near = surface.query(a, b, reach + p.embedded)
        on_segment = a + (b - a) * near.s[:, None]
        # The same depth rule as the solver: behind an outward face counts as inside.
        behind = (sided[near.tri] == 1) & (near.dist > 1e-12) & (((on_segment - near.point) * near.normal).sum(1) < 0)
        overlap = torch.where(behind, reach + near.dist, reach - near.dist)
        region = surface.region[near.tri].long()
        slack[k].scatter_reduce_(0, region, overlap, "amax")
        ignored[k, region[overlap > p.embedded]] = True
    return SurfaceRules(thickness, ignored, slack, sided, rest_world)


def _triangle_sides(surface: CharacterSurface, rig: RigData) -> Tensor:
    """1 where a face winds outward from its bone at rest, so its back is the body's inside.
    0 for an inner layer facing its bone (inside a sleeve or collar), which nothing outside the body can reach.
    2 where the direction is ambiguous."""
    recording, tri = surface.recording, surface.tri.long()
    a, b, c = (surface.rest[tri[:, k]] for k in range(3))
    normal = torch.linalg.cross(b - a, c - a)
    centre = (a + b + c) / 3
    dominant = surface.weights_index.gather(1, surface.weights.argmax(1, keepdim=True))[:, 0].long()
    bone = dominant[tri[:, 0]]
    start = torch.stack([rig.bone_head(name) for name in recording.bones])[bone]
    axis = torch.stack([rig.bone_tail(name) for name in recording.bones])[bone] - start
    u = (((centre - start) * axis).sum(1) / (axis * axis).sum(1).clamp_min(1e-12)).clamp(0, 1)
    radial = centre - (start + axis * u[:, None])
    size = torch.linalg.vector_norm(normal, dim=1) * torch.linalg.vector_norm(radial, dim=1)
    cos = (normal * radial).sum(1) / size.clamp_min(1e-12)
    return torch.where(cos > 0.2, 1, torch.where(cos < -0.2, 0, 2)).int()


def packed(flags: Tensor) -> Tensor:
    """Booleans [n, k <= 64] as one int64 per row with bit c set for column c: the kernel's uint64 masks."""
    if flags.shape[1] > 64:
        raise ValueError(f"The kernel's masks hold 64 flags, not {flags.shape[1]}")
    bits = torch.arange(flags.shape[1], dtype=torch.int64)
    return torch.where(flags, torch.bitwise_left_shift(torch.ones_like(bits), bits), 0).sum(1)
