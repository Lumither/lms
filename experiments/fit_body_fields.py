"""Can a stored grid or a small network stand in for the exact body surface?

    uv run python -m experiments.fit_body_fields grid          # bind-pose distance grids per region
    uv run python -m experiments.fit_body_fields neural-data   # exact distances around recorded poses
    uv run python -m experiments.fit_body_fields neural-train  # one network per region
    uv run python -m experiments.fit_body_fields neural-eval   # errors on held-out frames

The results are the files lms.physics.contact.GridSDF and NeuralSDF read, see lms/physics/contact/body_fields.py.
Replacing one changes the identity of every run that uses it.
Training leaves out the kicks and the review window.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import torch
from torch import Tensor

from lms import Clip
from lms.assets import PatchworkStaccato, YYB10th
from lms.interop import npz
from lms.motion.skinning import to_world
from lms.motion.surface_recording import SurfaceRecording
from lms.physics.contact.body_fields import (
    CLAMP,
    GRID,
    NETWORK,
    REGIONS,
    GridField,
    NeuralField,
    bone_index,
    make_net,
    pose_features,
)
from lms.physics.contact.lower_body import ClosedMesh, LowerBody, closed_lower_body
from lms.workspace import legacy
from lms.workspace.files import pending
from lms.workspace.paths import FIELDS

HELD_OUT = ((2400, 2800), (4600, 4900))  # frames, inclusive
GRID_STEP = 0.004  # armature units
MARGIN = 0.03  # armature units around a region
SAMPLES = legacy.result(FIELDS / "samples.npz", "M08-SDF/samples.npz")
TRAINED_ON, TESTED_ON, PER_FRAME = 400, 60, 12000


def region_of(recording: SurfaceRecording, mesh: ClosedMesh) -> Tensor:
    """[vertex] the region whose bone carries most of its weight."""
    bones = torch.tensor([bone_index(recording)[b] for b in REGIONS.values()])
    return (mesh.weights[:, :, None] * (mesh.weights_index[:, :, None] == bones)).sum(1).argmax(1)


def fit_grid(recording: SurfaceRecording) -> None:
    """Distance to each region's triangles in the bind pose, signed by the whole body."""
    mesh = closed_lower_body(recording)
    region, scale = region_of(recording, mesh), float(torch.linalg.vector_norm(recording.world[:3, 0]))
    body = LowerBody(recording, mesh)
    body.move(to_world(mesh.rest, recording.world))
    arrays: dict[str, Tensor | float] = {"step": GRID_STEP}
    corners = []
    for r, name in enumerate(REGIONS):
        mine = (region[mesh.tri.long()] == r).any(1)
        part = LowerBody(recording, replace(mesh, tri=mesh.tri[mine], region=mesh.region[mine]))
        part.move(to_world(mesh.rest, recording.world))
        points = mesh.rest[torch.unique(mesh.tri[mine]).long()]
        low, high = points.amin(0) - MARGIN, points.amax(0) + MARGIN
        axes = [torch.arange(float(a), float(b) + GRID_STEP, GRID_STEP, dtype=torch.float64) for a, b in zip(low, high)]
        cells = to_world(torch.cartesian_prod(*axes), recording.world)
        distance = part.signed_distance(cells, band=0.2).distance.abs() / scale
        distance = torch.where(body.winding(cells) > 0.5, -distance, distance).clamp(-CLAMP, CLAMP)
        arrays[f"g{r}"] = distance.reshape([len(a) for a in axes]).float()
        corners.append(low)
        print(f"{name}: {' x '.join(str(len(a)) for a in axes)} cells")
    npz.write(FIELDS / GRID.name, arrays | {"lo": torch.stack(corners)})


def sample(recording: SurfaceRecording) -> None:
    """Points near, around and inside the body with their exact signed distance, at random frames."""
    torch.manual_seed(0)
    held = torch.cat([torch.arange(a, b + 1) for a, b in HELD_OUT])
    frames = torch.randperm(len(recording.frames))[:TRAINED_ON].sort().values
    tested = held[torch.randperm(len(held))[:TESTED_ON]].sort().values
    mesh = closed_lower_body(recording)
    region, body = region_of(recording, mesh), LowerBody(recording, mesh)
    tri = mesh.tri[mesh.region >= 0].long()
    bones = [bone_index(recording)[b] for b in REGIONS.values()]
    rows = []
    for frame in torch.cat((frames, tested)).tolist():
        a, b, c = (body.pose(frame)[tri[:, k]] for k in range(3))
        normal = torch.linalg.cross(b - a, c - a)
        area = torch.linalg.vector_norm(normal, dim=1)
        pick = torch.multinomial(area, PER_FRAME, replacement=True)
        bary = torch.distributions.Dirichlet(torch.ones(3, dtype=torch.float64)).sample((PER_FRAME,))
        on_surface = (bary[..., None] * torch.stack((a[pick], b[pick], c[pick]), 1)).sum(1)
        # 60% within about 5 mm of the surface, 30% within 2 cm, and 10% anywhere in a 12 cm box.
        kind = torch.rand(PER_FRAME, 1, dtype=torch.float64)
        along = torch.randn(PER_FRAME, 1, dtype=torch.float64) * torch.where(kind < 0.6, 0.005, 0.02)
        anywhere = 0.12 * torch.rand(PER_FRAME, 3, dtype=torch.float64) - 0.06
        points = on_surface + torch.where(kind < 0.9, along * normal[pick] / area[pick, None], anywhere)
        exact = body.signed_distance(points, band=0.08)
        distance = torch.where(torch.isfinite(exact.distance), exact.distance, torch.sign(0.5 - exact.winding) * CLAMP)
        skin = body.skin[body.position_of[frame]]
        rows.append(dict(
            q=points, d=distance.clamp(-CLAMP, CLAMP), n=exact.normal, reg=region[tri[pick, 0]],
            trust=(exact.winding - exact.winding.round()).abs() < 0.25,  # elsewhere an open boundary makes inside ambiguous
            frame=torch.full((PER_FRAME,), frame), feats=pose_features(skin, bone_index(recording)).expand(PER_FRAME, -1),
            skin=skin[bones].expand(PER_FRAME, -1, -1, -1), is_test=torch.full((PER_FRAME,), bool((held == frame).any()))))
    npz.write(FIELDS / SAMPLES.name, {name: torch.cat([row[name] for row in rows]) for name in rows[0]})


def train(recording: SurfaceRecording, steps: int, width: int, device: str) -> None:
    samples = npz.read(SAMPLES)
    to_rest = torch.linalg.inv(recording.world)
    states, boxes = [], []
    for r, name in enumerate(REGIONS):
        torch.manual_seed(0)
        mine = (samples["reg"] == r) & ~samples["is_test"] & samples["trust"]
        pose = samples["skin"][mine, r].double()
        points = to_world(samples["q"][mine], to_rest)
        points = (torch.linalg.inv(pose[:, :, :3]) @ (points - pose[:, :, 3])[..., None])[..., 0].float()
        inputs = torch.cat((points, samples["feats"][mine].float()), 1).to(device)
        target = samples["d"][mine].float().to(device)
        net = make_net(width).to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=2e-3)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
        loss = torch.zeros(())
        for _ in range(steps):
            batch = torch.randint(len(inputs), (8192,), device=device)
            weight = 1 / (target[batch].abs() + 0.005)  # contact cares most about the surface
            loss = (weight * (net(inputs[batch])[:, 0] - target[batch]) ** 2).mean() / weight.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        print(f"{name}: {len(inputs)} samples, loss {float(loss):.2e}", flush=True)
        states.append({key: value.cpu() for key, value in net.state_dict().items()})
        boxes.append(torch.stack((points.amin(0) - 0.01, points.amax(0) + 0.01)))
    with pending(FIELDS / NETWORK.name) as out:
        torch.save(dict(state=states, boxes=torch.stack(boxes), width=width, regions=list(REGIONS)), out)


def evaluate(recording: SurfaceRecording) -> None:
    """Error against the exact surface on held-out frames, in millimetres."""
    samples = npz.read(SAMPLES)
    used = samples["is_test"] & samples["trust"]
    points, exact, frames = samples["q"][used], samples["d"][used], samples["frame"][used]
    report = {}
    for name, field in (("grid", GridField(recording)), ("neural", NeuralField(recording))):
        distance = torch.zeros_like(exact)
        began = time.perf_counter()
        for frame in torch.unique(frames).tolist():
            here = frames == frame
            distance[here] = field.values(points[here], field.state_at(frame))[0].clamp_max(CLAMP)
        error, near = 1000 * (distance - exact).abs(), exact.abs() < 0.01
        wrong_side = ((distance < 0) != (exact < 0))[exact.abs() > 0.001]
        report[name] = dict(mean=float(error.mean()), p99=float(error[:10**6].quantile(0.99)), max=float(error.max()),
                            near_surface_mean=float(error[near].mean()), wrong_side=float(wrong_side.double().mean()),
                            seconds_per_million_points=1e6 * (time.perf_counter() - began) / len(points))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("grid", "neural-data", "neural-train", "neural-eval"))
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--device", default="cpu", help="where networks train: cpu, mps or cuda")
    args = parser.parse_args()
    character = SurfaceRecording.load(Clip.open(character=YYB10th, motion=PatchworkStaccato).surface)
    if args.step == "grid":
        fit_grid(character)
    elif args.step == "neural-data":
        sample(character)
    elif args.step == "neural-train":
        train(character, args.steps, args.width, args.device)
    else:
        evaluate(character)
