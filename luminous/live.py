"""Interactive, orthographic rendering. History never enters stationary sample sums."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import Tensor

from .renderer import Film, Layers, display, lighting, resolve, trace_samples
from .shading import Studio


@dataclass
class History:
    film: Film
    layers: Layers
    moments: Tensor  # luminance and squared luminance
    count: Tensor


def neighborhood(value: Tensor) -> Tensor:
    return F.max_pool2d(value.permute(2, 0, 1).unsqueeze(0), 3, 1, 1)[0].permute(
        1, 2, 0
    )


def reproject(now: History, old: History) -> History:
    """Gather previous samples at current world positions, excluding disocclusions."""
    film, prev = now.film, old.film
    a, b = now.layers, old.layers
    ids = torch.arange(
        film.width * film.height, device=a.depth.device, dtype=torch.int32
    )
    p, _ = film.rays(ids, a.depth.new_full((len(ids), 2), 0.5))
    p[:, 2] = film.eye - a.depth.flatten()
    if film.rotation is not None and film.pivot is not None:
        p = (p - film.pivot) @ film.rotation + film.pivot
    if prev.rotation is not None and prev.pivot is not None:
        p = (p - prev.pivot) @ prev.rotation.T + prev.pivot
    step = prev.span / prev.width
    x = ((p[:, 0] - prev.left) / step).floor().int()
    y = ((p[:, 1] - prev.top) / step).floor().int()
    inside = (x >= 0) & (x < prev.width) & (y >= 0) & (y < prev.height)
    index = (y * prev.width + x).clamp(0, prev.width * prev.height - 1)

    def fetch(data: Tensor) -> Tensor:
        return data.flatten(0, 1)[index].view(film.height, film.width, -1)

    depth = (prev.eye - p[:, 2]).view_as(a.depth)
    accept = (
        inside.view_as(a.depth)
        & (a.coverage > 0.99)
        & (fetch(b.coverage) > 0.99)
        & ((depth - fetch(b.depth)).abs() < 2 * max(step, film.span / film.width))
        & ((a.normal * fetch(b.normal)).sum(-1, keepdim=True) > 0.95)
        & ((a.albedo - fetch(b.albedo)).abs().amax(-1, keepdim=True) < 0.12)
    )
    past = fetch(old.count).clamp_max(7) * accept
    count = now.count + past
    weight = past / count
    current = torch.cat((a.direct, a.indirect), -1)
    prior = fetch(torch.cat((b.direct, b.indirect), -1))
    prior = prior.clamp(-neighborhood(-current), neighborhood(current))
    direct, indirect = torch.lerp(current, prior, weight).split(3, -1)
    moments = torch.lerp(now.moments, fetch(old.moments), weight)
    return History(film, replace(a, direct=direct, indirect=indirect), moments, count)


def variance_of_mean(moments: Tensor, count: Tensor) -> Tensor:
    mean, square = moments.split(1, -1)
    return (square - mean.square()).clamp_min(0) / (count - 1).clamp_min(1)


def composite(frame: History, studio: Studio, svgf: bool) -> Tensor:
    """Use temporal moments and a local estimate where history is short."""
    variance = None
    if svgf:
        local = F.avg_pool2d(
            frame.moments.permute(2, 0, 1)[None], 3, 1, 1, count_include_pad=False
        )[0].permute(1, 2, 0)
        variance = variance_of_mean(frame.moments, frame.count)
        variance = torch.where(
            frame.count < 4, variance_of_mean(local, frame.count), variance
        )
    direct, bounce = lighting(
        frame.layers, frame.film.span / frame.film.width, studio.settings, variance
    )
    return display(direct + studio.settings.bounce * bounce, studio.settings)


def progressive(
    studio: Studio,
    film: Film,
    samples: int,
    seed: int,
    threshold: float,
    cancelled: Callable[[], bool],
) -> Iterator[tuple[int, History, bool]]:
    """Stream increasing SPP, retiring only stable pixels after four samples."""
    device = studio.scene.device
    size = film.width * film.height
    sequence = (
        torch.quasirandom.SobolEngine(8, scramble=True, seed=seed)
        .draw(samples)
        .to(device)
    )
    offsets = torch.rand(size, 8, generator=torch.Generator().manual_seed(seed + 1)).to(
        device
    )
    sums = torch.zeros((size, 20), device=device)
    count = sums.new_zeros(size, 1)
    weights = sums.new_tensor([0.2126, 0.7152, 0.0722])
    active = torch.arange(size, device=device, dtype=torch.int32)
    previous = 0
    stops = [s for s in (1, 4, 8, 16, 32, 64, 128, 256) if s < samples] + [samples]
    for stop in stops:
        for seq in sequence[previous:stop].split(8):
            for ids in active.split(131072 // len(seq)):
                if cancelled():
                    return
                noise = ((seq[:, None, :] + offsets[ids][None]) % 1).reshape(-1, 8)
                raw = trace_samples(studio, film, ids.repeat(len(seq)), noise)
                luminance = (
                    (raw[:, :3] + studio.settings.bounce * raw[:, 3:6]) * weights
                ).sum(1, keepdim=True)
                values = torch.cat((raw, luminance, luminance.square()), 1)
                sums[ids] += values.view(len(seq), -1, 20).sum(0)
                count[ids] += len(seq)
        if cancelled():
            return
        means = sums / count
        shape = (film.height, film.width, -1)
        frame = History(
            film,
            resolve(means[:, :18], film, 1),
            means[:, 18:].view(shape),
            count.view(shape),
        )
        if threshold > 0 and 4 <= stop < samples:
            error = variance_of_mean(frame.moments, frame.count).sqrt()
            coverage = frame.layers.coverage
            noisy = (error > threshold * (0.2 + frame.moments[..., :1])) | (
                (coverage > 0) & (coverage < 1)
            )
            # Protect a one-pixel band around edges and never reactivate retired pixels.
            keep = neighborhood(noisy.float()).flatten().bool()
            active = active[keep[active]]
        yield stop, frame, stop == samples or not len(active)
        if not len(active):
            return
        previous = stop
