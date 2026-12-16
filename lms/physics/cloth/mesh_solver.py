"""Triangle-mesh cloth advanced by csrc/garment.cpp.

XPBD springs along mesh edges with stiffness in N/m, signed dihedral bending with rest angles in N m,
a hard strain limit, stiffness-proportional damping, quadratic air drag along the normal,
body contact with thickness and friction, and vertex-triangle contact between sheets.
The papers behind each part are named in the native source.
"""

from __future__ import annotations

import ctypes as ct
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from lms.geometry import directed_edges
from lms.physics.cloth.sheets import LAYERS, Sheets
from lms.physics.contact.lower_body import LowerBody
from lms.physics.native import BodyFunction, GarmentStruct, MeshStruct, Pointer, garment_library, view
from lms.physics.parameters import Params

REAL = torch.float64
BODY_SEARCH = 0.02  # metres around the body in which contact is looked for
LAYER_FRICTION = 0.2  # Coulomb friction between sheets


@dataclass(frozen=True)
class Material:
    density: float  # kg/m^2
    warp: float  # N/m, Young's modulus times thickness down the skirt
    weft: float  # N/m
    shear: float  # N/m
    bend: float  # N m
    crease: float  # bending stiffness multiplier on pressed folds
    crease_angle: float  # degrees of rest dihedral that make an edge a fold
    damping: float  # s, stiffness-proportional (Rayleigh) time constant of membrane and bending
    stretch_limit: float  # maximum strain
    air: float  # normal drag coefficient Cd
    drag: float  # 1/s isotropic, for still air


def materials(settings: Params) -> dict[str, Material]:
    names = Material.__dataclass_fields__
    return {layer: Material(**{n: getattr(settings, f"garment_{layer}_{n}") for n in names}) for layer in LAYERS}


class GarmentSolver:
    """The sheets' state and the arrays the native solver reads. `x` [vertex, 3] is world metres, float64."""

    def __init__(self, sheets: Sheets, settings: Params) -> None:
        self.sheets = sheets
        p, n = settings, len(sheets.rest)
        fabric = [materials(p)[layer.name] for layer in sheets.layers]
        area = _triangle_areas(sheets)
        of_vertex = torch.repeat_interleave(torch.arange(len(fabric)), torch.tensor([layer.count for layer in sheets.layers]))
        self.x, self.v, self.xp = sheets.rest.clone(), torch.zeros(n, 3, dtype=REAL), torch.zeros(n, 3, dtype=REAL)
        self.pin0, self.pin1 = sheets.rest.clone(), sheets.rest.clone()
        self.mass = torch.zeros(n, dtype=REAL)
        for k in range(3):
            self.mass.index_add_(0, sheets.tri[:, k], _per_layer(fabric, "density")[sheets.tri_layer.long()] * area / 3)
        self.w = torch.where(sheets.pinned | (self.mass <= 0), 0.0, 1 / self.mass.clamp_min(1e-12))
        edge, edge_data = _springs(sheets, area, fabric)
        self.contact_tri, self.contact_n = torch.full((n,), -1, dtype=torch.int32), torch.zeros(n, 3, dtype=REAL)
        self.flag = torch.zeros(n, dtype=torch.int32)  # bit 1 touched the body, bit 2 touched cloth
        self.stats = torch.zeros(8, dtype=REAL)  # native counters, see csrc/garment.cpp
        self.body: LowerBody | None = None

        self.lib = garment_library()
        self.struct = g = GarmentStruct()
        g.point(x=self.x, v=self.v, xp=self.xp, w=self.w, pin0=self.pin0, pin1=self.pin1, rest=sheets.rest,
                drag=_per_layer(fabric, "drag")[of_vertex],
                aero=(p.garment_air_density * _per_layer(fabric, "air") / (2 * _per_layer(fabric, "density")))[of_vertex],
                thick=torch.full((n,), p.garment_thickness, dtype=REAL), vert_layer=of_vertex.int(),
                tri=sheets.tri, tri_layer=sheets.tri_layer, tri_data=_triangle_data(sheets, area, fabric),
                edge=edge, edge_data=edge_data, bend=sheets.bend, bend_data=_bending(sheets, area, fabric),
                contact_tri=self.contact_tri, contact_n=self.contact_n, flag=self.flag, stats=self.stats)
        g.n, g.nt, g.ne, g.nb = n, len(sheets.tri), len(edge), len(sheets.bend)
        g.friction, g.band = p.garment_friction, BODY_SEARCH
        g.cloth_thickness, g.cloth_friction = p.garment_cloth_thickness, LAYER_FRICTION
        g.cloth_contact = {"off": 0, "layers": 1, "all": 2}[p.garment_cloth_contact]
        g.substeps, g.iterations, g.dt, g.gravity = p.garment_substeps, p.garment_iterations, 1 / p.frame_rate, p.gravity

    def collide_with_body(self, body: LowerBody) -> None:
        """Contact with the exact skinned surface, inside the native solver."""
        self.body = body
        self.body0, self.body1, previous = (torch.zeros_like(body.x) for _ in range(3))
        self.struct.body = ct.pointer(body.struct)
        self.struct.point(body_nodes=body.dipoles, body0=self.body0, body1=self.body1, body_prev=previous)

    def collide_with_query(self, query: Callable[[float, float, Tensor], Tensor]) -> None:
        """Contact with any body that answers BodyQuery.query, called once per substep.
        The points it receives are the solver's own memory and only valid during the call."""

        def call(start_fraction: float, end_fraction: float, n: int, x: Any, out: Any) -> None:
            view(out, n, 7).copy_(query(start_fraction, end_fraction, view(x, n, 3)))

        self._callback = BodyFunction(call)  # kept alive for as long as native code may call it
        self.struct.ext = self._callback
        self.struct.body = Pointer(MeshStruct)()

    def step(self, pins: tuple[Tensor, Tensor], body: tuple[Tensor, Tensor]) -> Tensor:
        """Advance one animation frame. Both arguments are positions at its start and end:
        pins [vertex, 3], of which only pinned vertices are read, and body vertices.
        Returns the native counters [8]. Raises FloatingPointError if the state stops being finite."""
        self.pin0[:], self.pin1[:] = pins
        if self.body is not None:
            self.body0[:], self.body1[:] = body
        self.lib.garment_frame(ct.byref(self.struct))
        if not torch.isfinite(self.x).all():
            raise FloatingPointError("garment state became non-finite")
        return self.stats.clone()


def _per_layer(fabric: list[Material], name: str) -> Tensor:
    return torch.tensor([getattr(m, name) for m in fabric], dtype=REAL)


def _corners(sheets: Sheets) -> list[Tensor]:
    return [sheets.rest[sheets.tri[:, k].long()] for k in range(3)]


def _triangle_areas(sheets: Sheets) -> Tensor:
    a, b, c = _corners(sheets)
    return 0.5 * torch.linalg.vector_norm(torch.linalg.cross(b - a, c - a), dim=1)


def _springs(sheets: Sheets, area: Tensor, fabric: list[Material]) -> tuple[Tensor, Tensor]:
    """Every mesh edge [e, 2] and its data [e, 4]: rest length, compliance (m/N), damping (s), strain limit.

    An edge stands for the third of each adjacent triangle.
    Its stiffness blends warp and weft by how vertical it is."""
    edges, inverse = torch.unique(directed_edges(sheets.tri).sort(1).values, dim=0, return_inverse=True)
    edge_area = torch.zeros(len(edges), dtype=REAL).index_add_(0, inverse, (area / 3).repeat(3))
    layer = torch.zeros(len(edges), dtype=torch.long).index_copy_(0, inverse, sheets.tri_layer.long().repeat(3))
    along = sheets.rest[edges[:, 0].long()] - sheets.rest[edges[:, 1].long()]
    length = torch.linalg.vector_norm(along, dim=1)
    vertical = along[:, 2].abs() / length.clamp_min(1e-12)
    stiffness = _per_layer(fabric, "warp")[layer] * vertical**2 + _per_layer(fabric, "weft")[layer] * (1 - vertical**2)
    return edges.int(), torch.stack((length, length**2 / (stiffness * edge_area), _per_layer(fabric, "damping")[layer],
                                     _per_layer(fabric, "stretch_limit")[layer]), 1)


def _bending(sheets: Sheets, area: Tensor, fabric: list[Material]) -> Tensor:
    """Data [b, 3] of every bending edge: rest angle, compliance, damping.
    The weight is the discrete shell's 3 |e|^2 / (A1 + A2); pressed folds are stiffer by the crease factor."""
    edge = sheets.bend[:, :2].sort(1).values
    edges, inverse = torch.unique(directed_edges(sheets.tri).sort(1).values, dim=0, return_inverse=True)
    both_areas = torch.zeros(len(edges), dtype=REAL).index_add_(0, inverse, area.repeat(3))
    layer_of = torch.zeros(len(edges), dtype=torch.long).index_copy_(0, inverse, sheets.tri_layer.long().repeat(3))
    count = len(sheets.rest)
    k = torch.searchsorted(edges[:, 0].long() * count + edges[:, 1], edge[:, 0].long() * count + edge[:, 1])
    layer = layer_of[k]
    length = torch.linalg.vector_norm(sheets.rest[edge[:, 0].long()] - sheets.rest[edge[:, 1].long()], dim=1)
    folded = sheets.rest_angle.abs() > torch.deg2rad(_per_layer(fabric, "crease_angle"))[layer]
    stiffness = _per_layer(fabric, "bend")[layer] * torch.where(folded, _per_layer(fabric, "crease")[layer], 1.0)
    return torch.stack((sheets.rest_angle, 1 / (stiffness * 3 * length**2 / both_areas[k]), _per_layer(fabric, "damping")[layer]), 1)


def _triangle_data(sheets: Sheets, area: Tensor, fabric: list[Material]) -> Tensor:
    """Data [t, 10] of every triangle: inverse rest frame (4), area, warp, weft and shear compliance, damping, strain limit.
    The springs carry the membrane, so compliance -1 switches the triangle strain rows off."""
    off = torch.full((len(area), 3), -1.0, dtype=REAL)
    damping = _per_layer(fabric, "damping")[sheets.tri_layer.long()]
    return torch.cat((_inverse_rest_frames(sheets).flatten(1), area[:, None], off, damping[:, None], torch.zeros(len(area), 1, dtype=REAL)), 1)


def _inverse_rest_frames(sheets: Sheets) -> Tensor:
    """Inverse of each rest triangle's edges in its warp (down, projected) and weft frame, [t, 2, 2]."""
    a, b, c = _corners(sheets)
    e1, e2 = b - a, c - a
    n = torch.linalg.cross(e1, e2)
    n = n / torch.linalg.vector_norm(n, dim=1, keepdim=True).clamp_min(1e-18)
    down = torch.tensor([0.0, 0.0, -1.0], dtype=REAL)
    warp = down - (n @ down)[:, None] * n
    level = torch.linalg.vector_norm(warp, dim=1, keepdim=True) < 0.2  # nearly horizontal faces: any in-plane direction
    warp = torch.where(level, e1, warp)
    warp = warp / torch.linalg.vector_norm(warp, dim=1, keepdim=True)
    frame = torch.stack((warp, torch.linalg.cross(n, warp)), 1)
    return torch.linalg.inv(frame @ torch.stack((e1, e2), 2))
