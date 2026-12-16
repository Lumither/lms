"""Direct stylized shading and a separate diffuse Monte Carlo estimator."""

from typing import NamedTuple, Protocol

import torch
import torch.nn.functional as F
from torch import Tensor

from .scene import Scene, Surface


class RayQuery(Protocol):
    """Float32 [N,3] rays and [N,1] alpha samples -> int32 [N] IDs, float32 [N,4] hits.
    kind 0/1 returns (u,v,distance,fringe) for camera/bounce rays, -1 ID on miss.
    kind 2 returns shadow transmittance in column 2.
    """

    def __call__(
        self,
        origins: Tensor,
        directions: Tensor,
        variate: Tensor,
        kind: int = 0,
        far: float = 5000.0,
    ) -> tuple[Tensor, Tensor]: ...


class Shading(NamedTuple):
    direct: Tensor
    indirect: Tensor
    emission: Tensor
    albedo: Tensor
    normal: Tensor
    ao: Tensor


def dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(-1, keepdim=True)


def basis(n: Tensor) -> tuple[Tensor, Tensor]:
    # Duff et al. Orthonormal basis without a pole at either end.
    x, y, z = n.split(1, dim=-1)
    s = torch.where(z >= 0, 1.0, -1.0)
    a = -1 / (s + z)
    return torch.cat([1 + s * x * x * a, s * x * y * a, -s * x], 1), torch.cat(
        [x * y * a, s + y * y * a, -y], 1
    )


def cosine_sample(n: Tensor, u: Tensor, v: Tensor) -> Tensor:
    x, y = basis(n)
    theta = 2 * torch.pi * v
    return (x * theta.cos() + y * theta.sin()) * u.sqrt() + n * (1 - u).sqrt()


def smooth(a: float, b: float, x: Tensor) -> Tensor:
    t = ((x - a) / (b - a)).clamp(0, 1)
    return t.square() * (3 - 2 * t)


class Studio:
    def __init__(
        self, scene: Scene, query: RayQuery, *, wavefront: bool = False
    ) -> None:
        self.wavefront = wavefront
        self.colors: dict[tuple[float, float, float], Tensor] = {}
        self.scene, self.query = scene, query
        c = self.settings = scene.settings
        self.key = F.normalize(self.rgb(*c.key_direction))
        self.rim = F.normalize(self.rgb(*c.rim_direction))
        self.fill = self.rgb(*c.fill_color) * c.fill_power
        self.sun = self.rgb(*c.key_color) * c.key_power
        self.teal = self.rgb(*c.rim_cool)
        self.rose = self.rgb(*c.rim_color)
        self.skin_tint = self.rgb(*c.skin_tint)
        self.hair_tint = self.rgb(*c.hair_tint)

    def rgb(self, r: float, g: float, b: float) -> Tensor:
        key = (r, g, b)
        if key not in self.colors:
            self.colors[key] = torch.tensor(
                [key], device=self.scene.device, dtype=torch.float32
            )
        return self.colors[key]

    def background(self, xy: Tensor) -> Tensor:
        x, y = ((xy - self.rgb(660.0, 1080.0, 0)[:, :2]) / 1150).split(1, dim=-1)

        def pool(cx: float, cy: float, sx: float, sy: float) -> Tensor:
            return (-(((x - cx) / sx) ** 2) - ((y - cy) / sy) ** 2).exp()

        bg = (
            self.rgb(0.003, 0.005, 0.018)
            + self.rgb(0.008, 0.082, 0.123) * pool(-0.38, -0.32, 0.56, 0.95)
            + self.rgb(0.092, 0.016, 0.063) * pool(0.48, -0.43, 0.50, 0.65)
            + self.rgb(0.03, 0.045, 0.088) * pool(0.05, 0.2, 0.49, 0.90)
            + self.rgb(0.012, 0.094, 0.136) * pool(0.04, 1.02, 0.52, 0.10)
        )
        return self.settings.background * bg * (1 - 0.7 * pool(0, 1.018, 0.37, 0.048))

    @staticmethod
    def lanes(samples: Tensor, active: Tensor | None) -> Tensor:
        return (
            samples if active is None else torch.where(active[:, None], samples, -1.0)
        )

    def visible(self, s: Surface, l: Tensor, active: Tensor | None = None) -> Tensor:
        _, h = self.query(
            s.p + s.n * 0.38,
            l.expand_as(s.p),
            self.lanes(torch.zeros_like(s.p[:, :1]), active),
            kind=2,
            far=3200.0,
        )
        return h[:, 2:3]

    def key_sample(self, u: Tensor, v: Tensor) -> Tensor:
        t, b = basis(self.key)
        a = 2 * torch.pi * v
        return F.normalize(
            self.key
            + self.settings.key_size * torch.sqrt(u) * (a.cos() * t + a.sin() * b)
        )

    def indirect(
        self, s: Surface, l: Tensor, samples: Tensor, active: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        # Cosine-weighted sampling cancels n·l / pi for a Lambertian receiver.
        # Return incident diffuse radiance BEFORE multiplication by its albedo.
        c = self.settings
        d = cosine_sample(s.n, samples[:, 0:1], samples[:, 1:2])
        ids, hit = self.query(
            s.p + s.n * 0.52,
            d,
            self.lanes(samples[:, 2:3], active),
            kind=1,
            far=max(c.gi_distance, c.ao_distance),
        )
        mask = (ids >= 0) & (hit[:, 2] <= c.gi_distance)
        # Keep fixed queue lengths on Metal. Integer gathers and masked
        # writes avoid nonzero(), boolean indexing and CPU hit-count reads.
        if self.wavefront:
            b = self.scene.surface(ids.clamp_min(0), hit, d)
            key = dot(b.n, l).clamp_min(0) * self.visible(b, l, mask)
            light = torch.where(mask[:, None], self.radiance(b, key), 0.0)
        else:
            light = torch.zeros_like(s.p)
            if mask.any():
                b = self.scene.surface(ids[mask], hit[mask], d[mask])
                key = dot(b.n, l[mask]).clamp_min(0) * self.visible(b, l[mask])
                light[mask] = self.radiance(b, key)
        occlusion = torch.where(
            (ids >= 0)[:, None],
            (1 - hit[:, 2:3] / c.ao_distance).clamp_min(0).square(),
            0.0,
        )
        return light, occlusion

    def radiance(self, b: Surface, key: Tensor) -> Tensor:
        c = self.settings
        return (
            b.base * (self.fill * c.gi_fill + self.sun * key)
            + b.emission * c.gi_emission
        )

    def material(
        self, s: Surface, fringe: Tensor, view: Tensor
    ) -> tuple[Tensor, Tensor]:
        c = self.settings
        m = s.material
        face = m == 1
        skin = m <= 1
        hair = (m == 19) | (m == 20) | (m == 22)
        eye = (m == 4) | (m == 10) | (m == 2)
        glass = (m == 26) | (m == 27)
        vinyl = (m == 24) | (m == 25) | (m == 13)
        n = s.n
        nv = dot(n, view).clamp(0, 1)
        rim = (1 - nv) ** c.rim_falloff
        tint = c.rim_power * torch.lerp(
            self.teal, self.rose, smooth(-0.53, 0.71, n[:, :1])
        )
        base = torch.where(skin, s.base * self.skin_tint, s.base)
        base = torch.where(
            face,
            base * (1 - fringe * c.fringe_shadow * self.rgb(0.23, 0.46, 0.38)),
            base,
        )
        base = torch.where(hair, base * self.hair_tint, base)
        base = torch.where(
            m == 4, base * ((1 - c.eye_contrast) + c.eye_contrast * base), base
        )
        base = torch.where(glass, base * c.film_gain, base)
        base = torch.where(m >= 31, base * 0.44, base)
        fabric = (m >= 11) & (m <= 16) & ~vinyl
        base = torch.where(fabric, base * c.fabric_gain, base)
        base = torch.where(face, base * self.rgb(1.0, 0.98, 0.96), base)

        # Fixed, broad studio cards. The anisotropic response follows the
        # interpolated +V hair tangent rather than a screen-space band.
        half = F.normalize(self.key + view)
        nh = dot(n, half).clamp(0, 1)
        rough = torch.where(vinyl, c.vinyl_roughness, s.roughness.clamp(0.34, 0.74))
        rough = torch.where(fabric, (rough * c.fabric_roughness).clamp(0.05, 1), rough)
        a2 = rough**4
        spec = (0.005 * a2 / ((1 - nh.square() * (1 - a2)) ** 2 + 1.0e-5)).clamp_max(
            0.52
        )
        spec = torch.where(skin, spec * c.skin_spec, spec)
        spec = torch.where(vinyl, spec * c.vinyl_spec, spec)
        spec = torch.where(eye, spec * 0.1, spec)
        sheen = (
            c.hair_primary
            * torch.exp(-(((dot(s.tangent, half) - c.hair_shift) / c.hair_width) ** 2))
            + c.hair_secondary
            * torch.exp(
                -(
                    (
                        (dot(s.tangent, half) - c.hair_secondary_shift)
                        / c.hair_secondary_width
                    )
                    ** 2
                )
            )
        ) * nh
        reflection = c.key_power * torch.where(
            hair, self.rgb(0.66, 0.97, 1.1) * sheen, spec * self.rgb(0.81, 0.92, 1.06)
        )
        strip = torch.exp(
            -(((n[:, :1] + 0.29) / 0.087) ** 2) - ((n[:, 1:2] - 0.15) / 0.52) ** 2
        )
        reflection = reflection + torch.where(
            vinyl, c.vinyl_strip * strip * self.rgb(0.16, 0.24, 0.37), 0.0
        )
        reflection = reflection + torch.where(
            glass, c.film_spec * tint * (0.11 + 0.38 * rim), 0.0
        )
        reflection = reflection + tint * rim * torch.where(
            skin, 0.074, torch.where(eye, 0.015, 0.23)
        )
        # The light card is reflected by virtual corneas fitted to both
        # original iris meshes. Leave the independent PMX highlight intact.
        right_eye, left_eye = self.scene.eyes.unbind(0)
        d0, d1 = s.p[:, :2] - right_eye, s.p[:, :2] - left_eye
        d = torch.where(dot(d0, d0) < dot(d1, d1), d0, d1)
        dx, dy = d[:, 0:1], d[:, 1:2]
        arc = torch.exp(-(((dy - 10 + 0.29 * dx) / 4.4) ** 2) - (dx / 14) ** 4)
        card = torch.exp(-(((dx - 7) / 2.7) ** 2) - ((dy + 8) / 5.4) ** 2)
        reflection += torch.where(
            m == 4, self.teal * c.eye_arc * arc + card * c.eye_card, 0.0
        )
        return base, reflection

    def shade(
        self,
        s: Surface,
        fringe: Tensor,
        samples: Tensor,
        view: Tensor,
        active: Tensor | None = None,
    ) -> Shading:
        c = self.settings
        m = s.material
        skin, face, hair = m <= 1, m == 1, (m == 19) | (m == 20) | (m == 22)
        eye = (m == 4) | (m == 10) | (m == 2)
        key = self.key_sample(samples[:, 0:1], samples[:, 1:2])
        vis = self.visible(s, key, active)
        nl = dot(s.n, key).clamp_min(0)
        back = (
            c.rim_power
            * self.visible(s, self.rim, active)
            * dot(s.n, self.rim).clamp_min(0)
        )
        bounced, ao = self.indirect(s, key, samples[:, 2:], active)
        base, spec = self.material(s, fringe, view)
        ambient = (
            self.fill
            * (1 - c.ao_strength * ao)
            * (0.94 - c.fill_gradient * s.n[:, 1:2])
        )
        keylight = self.sun * nl * (c.shadow_floor + (1 - c.shadow_floor) * vis)
        soft = torch.where(face, c.face_soft, torch.where(skin, c.skin_soft, 0.0))
        diffuse = (ambient + keylight) * (1 - soft) + soft * self.rgb(1.0, 0.98, 0.98)
        diffuse += back * self.rose * 0.48
        diffuse = torch.where(eye, diffuse * 0.4 + 0.83, diffuse)
        direct = base * diffuse + spec * (0.68 + 0.32 * vis)
        direct += back * torch.where(
            hair, c.hair_back * self.rgb(0.32, 0.81, 1.02), self.rose * 0.25
        )
        direct += torch.where(
            skin,
            c.skin_warmth * self.rgb(0.084, 0.013, 0.011) * ao * (c.ao_strength / 0.72),
            0.0,
        )
        direct += torch.where(m == 10, s.base * c.eye_glint, 0.0)
        direct += s.emission
        # Keep eye overlays legible under indirect illumination.
        indirect = base * bounced * torch.where(eye, c.eye_bounce, 1.0)
        return Shading(direct, indirect, s.emission, base, s.n, ao)
