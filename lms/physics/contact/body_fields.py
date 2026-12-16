"""Distance fields of the lower body that follow its bones: stored grids and a learned network.

Five regions (hips, thighs, shins) each answer queries in their bone's bind pose.
Grids carry the bind-pose distance rigidly,
so they are exact away from joints and approximate where skinning bends the surface.
Networks also see the hip and knee rotations.

The small per-region networks follow Akar et al. 2024,
"Shallow Signed Distance Functions for Kinematic Collision Bodies" (preprint), https://arxiv.org/abs/2411.06719.
Two differences are ours.
The paper makes network weights depend linearly on joint angles; here the pose is an input feature.
The paper learns which region's answer is valid; here the nearest surface among regions whose box contains the point wins.

The region boxes, grid step and 5 cm clamp are heuristics.
The clamp marks "far" and is not a distance.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from lms.interop import npz
from lms.motion.skinning import SkinMotion
from lms.motion.surface_recording import SurfaceRecording
from lms.workspace import legacy
from lms.workspace.paths import FIELDS

REGIONS = {"hips": "下半身", "thigh_l": "足D.L", "thigh_r": "足D.R", "shin_l": "ひざD.L", "shin_r": "ひざD.R"}
PARENT = {"足D.L": "下半身", "足D.R": "下半身", "ひざD.L": "足D.L", "ひざD.R": "足D.R"}
POSE_BONES = tuple(PARENT)  # the joint rotations the networks see
CLAMP = 0.05  # metres

GRID = legacy.result(FIELDS / "grid.npz", "M08-SDF/grid.npz")
NETWORK = legacy.result(FIELDS / "neural-w128.pt", "M08-SDF/neural-w128.pt")


def bone_index(recording: SurfaceRecording) -> dict[str, int]:
    return {b: recording.bones.index(b) for b in {*REGIONS.values(), *POSE_BONES}}


def pose_features(bones: Tensor, index: dict[str, int]) -> Tensor:
    """[..., 24]: the first two columns of each pose bone's rotation relative to its parent, from skin matrices [..., bone, 3, 4]."""
    rotation = bones[..., :3].double()
    child = rotation[..., [index[b] for b in POSE_BONES], :, :]
    parent = rotation[..., [index[PARENT[b]] for b in POSE_BONES], :, :]
    return (parent.mT @ child)[..., :2].mT.flatten(-3)


class RegionField:
    """Shared transforms of the region fields. Subclasses implement `region_distance`."""

    def __init__(self, recording: SurfaceRecording) -> None:
        self.motion = SkinMotion.recorded(recording)
        self.world = recording.world
        self.scale = float(torch.linalg.vector_norm(recording.world[:3, 0]))
        self.index = bone_index(recording)
        self.region_bones = [self.index[b] for b in REGIONS.values()]
        self.start = self.end = self.motion.bones(None)

    def state_at(self, frame: int | None, blend: float = 1.0) -> Tensor:
        return self.motion.bones(frame, blend)

    def set_interval(self, start: Tensor, end: Tensor) -> None:
        self.start, self.end = start, end

    def region_distance(self, rest_points: Tensor, bones: Tensor) -> tuple[Tensor, Tensor]:
        """Distance [region, n] (m) and its gradient [region, n, 3] at points [region, n, 3] in each region's bind pose.
        Infinite outside the region's box."""
        raise NotImplementedError

    def values(self, points: Tensor, bones: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Signed distance [n] (m, negative inside), outward unit normal [n, 3] and answering region [n] of world points.
        Points outside every region read CLAMP.

        Each region answers only inside its own box and the nearest surface wins.
        A minimum over regions would let a field carried by one bone report another bone's interior."""
        to_region = self._to_world(bones)
        distance, gradient = self.region_distance(_apply(torch.linalg.inv(to_region)[:, None], points), bones)
        region = distance.abs().argmin(0)
        each = torch.arange(len(points), device=distance.device)
        d, g = distance[region, each].double(), gradient[region, each].double()
        normal = (to_region[region, :3, :3] @ g[..., None])[..., 0]
        normal = normal / torch.linalg.vector_norm(normal, dim=1, keepdim=True).clamp_min(1e-12)
        return torch.where(torch.isfinite(d), d, CLAMP), normal, region

    def query(self, start_fraction: float, end_fraction: float, points: Tensor) -> Tensor:
        """See body_queries.BodyQuery.query."""
        start, end = self.start.double(), self.end.double()
        now, before = (torch.lerp(start, end, t).float() for t in (end_fraction, start_fraction))
        d, n, region = self.values(points, now)
        surface = points - d[:, None] * n
        on_bone = _apply(torch.linalg.inv(self._to_world(now))[region], surface)
        moved = surface - _apply(self._to_world(before)[region], on_bone)
        return torch.cat((d[:, None], n, torch.where(d[:, None] < CLAMP, moved, 0.0)), 1)

    def _to_world(self, bones: Tensor) -> Tensor:
        """[region, 4, 4] float64 from each region's bind pose (armature units) to world.
        Between frames the matrices are interpolated entry by entry, so they are not exactly rigid."""
        M = torch.eye(4, dtype=torch.float64).repeat(len(self.region_bones), 1, 1)
        M[:, :3] = bones[self.region_bones]
        return self.world @ M


class GridField(RegionField):
    """Trilinear distance grids."""

    def __init__(self, recording: SurfaceRecording, path: Path = GRID) -> None:
        super().__init__(recording)
        arrays = npz.read(path)
        self.grids = [arrays[f"g{r}"].double() for r in range(len(REGIONS))]
        self.low, self.step = arrays["lo"].double(), float(arrays["step"])

    def region_distance(self, rest_points: Tensor, bones: Tensor) -> tuple[Tensor, Tensor]:
        offsets = 0.5 * self.step * torch.eye(3, dtype=torch.float64)
        distance = torch.stack([self._sample(r, p) for r, p in enumerate(rest_points)]) * self.scale
        gradient = torch.stack([torch.stack([self._sample(r, p + e) - self._sample(r, p - e) for e in offsets], -1)
                                for r, p in enumerate(rest_points)])
        return distance, torch.nan_to_num(gradient, posinf=0.0, neginf=0.0)

    def _sample(self, region: int, points: Tensor) -> Tensor:
        """Bind-pose distance (armature units); infinity outside the region's grid."""
        grid = self.grids[region]
        size = torch.tensor(grid.shape)
        u = (points - self.low[region]) / self.step
        cell = u.floor().long()
        inside = ((cell >= 0) & (cell < size - 1)).all(1)
        fraction = u - cell
        cell = torch.minimum(cell.clamp_min(0), size - 2)
        value = torch.zeros(len(points), dtype=grid.dtype)
        for corner in torch.cartesian_prod(*[torch.arange(2)] * 3):
            weight = torch.where(corner == 1, fraction, 1 - fraction).prod(1)
            value += weight * grid[tuple((cell + corner).unbind(1))]
        return torch.where(inside, value, torch.inf)


class NeuralField(RegionField):
    """One small network per region, float32. It is evaluated on `device`; queries and answers stay on the CPU."""

    def __init__(self, recording: SurfaceRecording, path: Path = NETWORK, device: str = "cpu", boxes: Tensor | None = None) -> None:
        super().__init__(recording)
        saved = torch.load(path, weights_only=False)
        boxes = boxes if boxes is not None else saved.get("boxes")
        if boxes is None:
            raise ValueError(f"{path.name} does not store its regions' boxes; train it again")
        self.device = torch.device(device)
        self.boxes = torch.as_tensor(boxes, device=self.device)  # [region, low and high, 3]
        self.nets = nn.ModuleList()
        for state in saved["state"]:
            net = make_net(saved["width"])
            net.load_state_dict(state)
            self.nets.append(net)
        self.nets.to(self.device).eval().requires_grad_(False)

    def region_distance(self, rest_points: Tensor, bones: Tensor) -> tuple[Tensor, Tensor]:
        points = rest_points.float().to(self.device).requires_grad_()
        features = pose_features(bones, self.index).float().to(self.device).expand(points.shape[1], -1)
        with torch.enable_grad():
            distance = torch.stack([net(torch.cat((p, features), 1))[:, 0] for net, p in zip(self.nets, points)])
            gradient, = torch.autograd.grad(distance.sum(), points)
        low, high = self.boxes[:, None, 0], self.boxes[:, None, 1]
        inside = ((points >= low) & (points <= high)).all(-1)
        return torch.where(inside, distance, torch.inf).detach().cpu(), gradient.cpu()


def make_net(width: int = 64, depth: int = 3) -> nn.Sequential:
    """Distance from a bind-pose point and the pose features."""
    sizes = [3 + 6 * len(POSE_BONES), *[width] * depth]
    hidden = [layer for a, b in zip(sizes, sizes[1:]) for layer in (nn.Linear(a, b), nn.Softplus(beta=100))]
    return nn.Sequential(*hidden, nn.Linear(width, 1))


def _apply(transform: Tensor, points: Tensor) -> Tensor:
    """4x4 transforms applied to points [..., 3], with broadcasting."""
    return (transform[..., :3, :3] @ points[..., None])[..., 0] + transform[..., :3, 3]
