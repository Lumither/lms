"""Orthographic tensor camera, streaming sample batches and joint filtering."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import DEFAULT, Settings
from .scene import Scene
from .shading import Studio


@dataclass(frozen=True)
class Film:
    width: int
    height: int
    span: float
    left: float
    top: float
    eye: float
    near: float = 0.0
    far: float = 5000.0
    rotation: Tensor | None = None
    pivot: Tensor | None = None

    @staticmethod
    def preset(scene: Scene, name: str, width: int) -> "Film":
        x, y, z = scene.center
        if name == "portrait":
            return Film(width, width, 456.0, 462.0, 11.0, z)
        if name == "bust":
            return Film(width, width, 1050.0, 224.0, -29.0, z)
        return Film(
            width,
            3 * width // 2,
            scene.span,
            x - scene.span / 2,
            y - 0.75 * scene.span,
            z,
        )

    def framed(self, settings: Settings) -> "Film":
        """Apply the same sensor crop to a CLI preset or an evaluated camera."""
        span = self.span / settings.zoom
        half = (self.span - span) / 2
        return replace(
            self,
            span=span,
            left=self.left + half + self.span * settings.shift_x,
            top=self.top
            + (half - self.span * settings.shift_y) * self.height / self.width,
        )

    def rays(self, pixel: Tensor, jitter: Tensor) -> tuple[Tensor, Tensor]:
        """Flattened pixel ids and [N,2] offsets in [0,1) -> two float32 [N,3] tensors."""
        x = pixel % self.width
        y = pixel // self.width
        step = self.span / self.width
        p = torch.stack(
            (
                (x + jitter[:, 0]) * step + self.left,
                (y + jitter[:, 1]) * step + self.top,
                torch.full_like(jitter[:, 0], self.eye - self.near),
            ),
            1,
        )
        direction = p.new_zeros((1, 3))
        direction[:, 2] = -1.0
        return p, direction.expand_as(p)


@dataclass
class Layers:
    """Linear float32 [H,W,3] images and [H,W,1] AO, coverage, depth."""

    direct: Tensor
    indirect: Tensor
    emission: Tensor
    albedo: Tensor
    normal: Tensor
    ao: Tensor
    coverage: Tensor
    depth: Tensor


def trace_samples(studio: Studio, film: Film, ids: Tensor, noise: Tensor) -> Tensor:
    p, d = film.rays(ids, noise[:, :2])
    background = studio.background(p[:, :2])
    if film.rotation is not None:
        # The Blender bridge supplies world-to-camera rows. Undo the
        # rotation for row-vector rays so lighting stays in world space.
        if film.pivot is None:
            raise ValueError("Camera rotation needs a pivot")
        p = (p - film.pivot) @ film.rotation + film.pivot
        d = -film.rotation[2:3].expand_as(p)
    index, hit = studio.query(p, d, noise[:, 2:3], far=film.far - film.near)
    valid = index >= 0
    sample = p.new_zeros(len(p), 18)
    sample[:, :3] = background
    if studio.wavefront:
        surface = studio.scene.surface(index.clamp_min(0), hit, d)
        layers = studio.shade(surface, hit[:, 3:4], noise[:, 3:], -d[:1], valid)
        foreground = torch.cat(
            (*layers, torch.ones_like(layers.ao), hit[:, 2:3] + film.near),
            1,
        )
        sample = torch.where(valid[:, None], foreground, sample)
    elif valid.any():
        surface = studio.scene.surface(index[valid], hit[valid], d[valid])
        layers = studio.shade(surface, hit[valid, 3:4], noise[valid, 3:], -d[:1])
        sample[valid] = torch.cat(
            (
                *layers,
                torch.ones_like(layers.ao),
                hit[valid, 2:3] + film.near,
            ),
            1,
        )
    return sample


def render(
    studio: Studio,
    film: Film,
    spp: int,
    batch: int,
    seed: int,
    progress: Callable[[float], None] | None = None,
) -> Layers:
    device = studio.scene.device
    sequence = (
        torch.quasirandom.SobolEngine(8, scramble=True, seed=seed).draw(spp).to(device)
    )
    count = film.width * film.height
    # Keep subpixel sample locations independent of tile boundaries and device.
    offsets = torch.rand(count, 8, generator=torch.Generator().manual_seed(seed + 1))
    if studio.wavefront:
        offsets = offsets.to(device)
    output = torch.zeros((count, 18), device=device)
    tile = max(1, batch // min(spp, 8))
    for start in range(0, count, tile):
        end = min(count, start + tile)
        ids = torch.arange(start, end, device=device, dtype=torch.int32)
        shift = offsets[start:end].to(device)
        for seq in sequence.split(min(8, batch)):
            noise = ((seq[:, None, :] + shift[None, :, :]) % 1).reshape(-1, 8)
            sample = trace_samples(studio, film, ids.repeat(len(seq)), noise)
            output[start:end] += sample.view(len(seq), -1, 18).sum(0)
        if progress is not None:
            progress(end / count)
    return resolve(output, film, spp)


def resolve(output: Tensor, film: Film, spp: int) -> Layers:
    values = (output / spp).view(film.height, film.width, -1)
    direct, indirect, emission, albedo, normal, ao, coverage, depth = values.split(
        [3, 3, 3, 3, 3, 1, 1, 1], -1
    )
    return Layers(
        direct,
        indirect,
        emission,
        albedo,
        F.normalize(normal, dim=-1),
        ao,
        coverage,
        depth / coverage.clamp_min(1.0e-6),
    )


def denoise(
    layers: Layers,
    scale: float,
    settings: Settings = DEFAULT,
    variance: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Joint à trous filtering. Limit direct filtering to two fine levels."""
    if settings.denoise_direct == settings.denoise_bounce == 0:
        return layers.direct, layers.indirect
    light = torch.cat((layers.direct, layers.indirect), 2)
    direct = layers.direct
    guide = torch.cat(
        (
            layers.normal * settings.normal_weight,
            layers.albedo * settings.albedo_weight,
            layers.emission * 5,
            layers.depth * settings.depth_weight / (10 + scale * 4),
            layers.coverage * 4,
        ),
        2,
    )
    for step in (1, 2, 4):
        luma = None
        if variance is not None:
            combined = light[..., :3] + settings.bounce * light[..., 3:]
            luma = (combined * combined.new_tensor([0.2126, 0.7152, 0.0722])).sum(
                -1, keepdim=True
            )
        acc = light * 4
        norm = torch.full_like(layers.coverage, 4.0)
        for a, b in ((1, 0), (0, 1), (1, 1), (1, -1)):
            dx, dy = a * step, b * step
            # Paired slices avoid wrapping opposite image edges.
            i = (slice(dx, None), slice(max(0, dy), None if dy >= 0 else dy))
            j = (slice(None, -dx or None), slice(max(0, -dy), None if dy <= 0 else -dy))
            weight = torch.exp(-(guide[i] - guide[j]).square().sum(2, keepdim=True))
            if variance is not None and luma is not None:
                sigma = (variance[i] + variance[j]).sqrt()
                weight *= torch.exp(-(luma[i] - luma[j]).abs() / (0.025 + 4 * sigma))
            if a * b == 0:
                weight *= 2.0
            acc[i] += light[j] * weight
            acc[j] += light[i] * weight
            norm[i] += weight
            norm[j] += weight
        light = acc / norm
        if step == 2:
            direct = torch.lerp(layers.direct, light[:, :, :3], settings.denoise_direct)
    return direct, torch.lerp(layers.indirect, light[:, :, 3:], settings.denoise_bounce)


def bloom(emission: Tensor, scale: float, settings: Settings = DEFAULT) -> Tensor:
    if not settings.bloom_power:
        return torch.zeros_like(emission)
    h, w, _ = emission.shape
    x = emission.permute(2, 0, 1)[None]
    glow = torch.zeros_like(x)
    for radius, gain in (
        (3.0, settings.bloom_inner),
        (11.0, settings.bloom_mid),
        (36.0, settings.bloom_outer),
        (85.0, settings.bloom_veil),
    ):
        stride = max(1, round(radius * settings.bloom_radius / scale * 0.7))
        low = F.avg_pool2d(
            x, min(stride, h, w), ceil_mode=True, count_include_pad=False
        )
        for _ in range(2):
            low = F.avg_pool2d(low, 3, 1, 1, count_include_pad=False)
        glow += (
            F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False) * gain
        )
    return glow[0].permute(1, 2, 0) * settings.bloom_power


def lighting(
    layers: Layers, scale: float, settings: Settings, variance: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    direct, bounce = denoise(layers, scale, settings, variance)
    return direct + bloom(layers.emission, scale, settings), bounce


def grade(linear: Tensor, settings: Settings) -> Tensor:
    x = linear * (2.0**settings.exposure)
    if settings.saturation != 1.0:
        gray = (x * x.new_tensor([0.2126, 0.7152, 0.0722])).sum(-1, keepdim=True)
        x = torch.lerp(gray, x, settings.saturation)
    return x


def tone_map(linear: Tensor, settings: Settings = DEFAULT) -> Tensor:
    """Blender applies its own sRGB transfer after this highlight shoulder."""
    x = grade(linear, settings).clamp_min(0)
    knee = settings.shoulder
    return x.clamp_max(knee) + (1 - knee) * (
        1 - torch.exp(-(x - knee).clamp_min(0) / (1 - knee))
    )


def srgb(mapped: Tensor) -> Tensor:
    return torch.where(
        mapped < 0.0031308, 12.92 * mapped, 1.055 * mapped.pow(1 / 2.4) - 0.055
    )


def display(linear: Tensor, settings: Settings = DEFAULT) -> Tensor:
    return srgb(tone_map(linear, settings))
