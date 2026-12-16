"""Tensor representation of a character asset, see character_asset.py, optionally with other geometry."""

import json
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TypeAlias

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

from . import yyb
from .config import DEFAULT, Settings

Array: TypeAlias = npt.NDArray[
    np.float32 | np.float64 | np.uint32 | np.int32 | np.int64 | np.uint8
]

Mesh: TypeAlias = tuple[int, Array, Array]


@dataclass
class Surface:
    """Float32 [N,3] vectors, int32 material [N,1], float32 roughness [N,1]."""

    p: torch.Tensor
    n: torch.Tensor
    tangent: torch.Tensor
    base: torch.Tensor
    material: torch.Tensor
    roughness: torch.Tensor
    emission: torch.Tensor


class Scene:
    center: Array
    span: float
    device: torch.device
    vertices: Tensor
    faces: Tensor
    layouts: Tensor
    atlas: Tensor
    properties: Tensor
    emission: Tensor
    tangents: Tensor

    def __init__(
        self,
        path: Path,
        device: torch.device,
        *,
        geometry: Iterable[Mesh] | None = None,
        settings: Settings = DEFAULT,
    ) -> None:
        """An evaluated mesh stream overrides the baked positions, normals, UVs and indices."""
        # Only accept the flat, non-interleaved, self-contained Studio export.
        file = path.read_bytes()
        magic, version, size, length, chunk = struct.unpack_from("<4sIII4s", file)
        if (magic, version, size, chunk) != (b"glTF", 2, len(file), b"JSON"):
            raise ValueError("Expected a GLB 2.0 file")
        doc = json.loads(file[20 : 20 + length])
        binary = memoryview(file)[28 + length :]
        if doc["asset"].get("generator") != "Luminous Studio":
            raise ValueError("Expected a Luminous character asset")

        def view(i: int) -> memoryview:
            info = doc["bufferViews"][i]
            begin = info.get("byteOffset", 0)
            return binary[begin : begin + info["byteLength"]]

        def read(i: int, kind: str) -> Array:
            acc = doc["accessors"][i]
            dtype = "<u4" if kind == "SCALAR" else "<f4"
            if acc["type"] != kind or acc["componentType"] != (
                5125 if kind == "SCALAR" else 5126
            ):
                raise ValueError(f"Unexpected GLB accessor {i}")
            width = {"SCALAR": 1, "VEC3": 3, "VEC2": 2}[kind]
            return np.frombuffer(view(acc["bufferView"]), dtype).reshape(
                acc["count"], width
            )

        atlas: list[Array] = []
        offsets: list[tuple[int, int, int]] = []
        data: list[list[float]] = []
        total = 0
        for image in doc["images"]:
            rgba = np.asarray(
                Image.open(BytesIO(view(image["bufferView"]))).convert("RGBA")
            )
            h, w = rgba.shape[:2]
            if min(h, w) < 2 or total + w * h > 2**29:
                raise ValueError("Invalid atlas size")
            offsets.append((total, w, h))
            atlas.append(rgba.reshape(-1, 4))
            total += w * h
        pixels = torch.from_numpy(np.concatenate(atlas))
        # Duplicate a constant texel to keep the stand on the same sampling path.
        fallback = torch.full((4, 4), 255, dtype=torch.uint8)
        pixels = torch.cat([pixels, fallback])
        layouts: list[tuple[int, int, int]] = []
        for m in doc["materials"]:
            pbr = m["pbrMetallicRoughness"]
            texture = pbr.get("baseColorTexture")
            layouts.append(
                offsets[doc["textures"][texture["index"]]["source"]]
                if texture
                else (total, 2, 2)
            )
            data.append(
                [
                    *pbr.get("baseColorFactor", [1.0, 1.0, 1.0])[:3],
                    pbr["roughnessFactor"],
                ]
            )
        for node in doc["nodes"]:
            if "camera" in node:
                cam = doc["cameras"][node["camera"]]["orthographic"]
                self.center = self.world(np.array(node["translation"]))
                self.span = 2400 * cam["xmag"]

        # Index materials by Luminous part, not by their order in the GLB.
        by_part: dict[int, int] = {}
        for node in doc["nodes"]:
            if "mesh" in node:
                mat = int(doc["meshes"][node["mesh"]]["primitives"][0]["material"])
                by_part[int(node.get("extras", {}).get("luminousPart", mat))] = mat
        if sorted(by_part) != list(range(len(by_part))) or not all(
            0 <= m < len(layouts) for m in by_part.values()
        ):
            raise ValueError("Invalid Studio material mapping")
        layouts = [layouts[by_part[i]] for i in range(len(by_part))]
        data = [data[by_part[i]] for i in range(len(by_part))]

        def baked() -> Iterator[Mesh]:
            for node in doc["nodes"]:
                if "mesh" not in node:
                    continue
                prim = doc["meshes"][node["mesh"]]["primitives"][0]
                attr = prim["attributes"]
                mat = int(node.get("extras", {}).get("luminousPart", prim["material"]))
                p = self.world(read(attr["POSITION"], "VEC3"))
                n = read(attr["NORMAL"], "VEC3") * [1, -1, 1]
                uv = (
                    read(attr["TEXCOORD_0"], "VEC2")
                    if "TEXCOORD_0" in attr
                    else np.zeros((len(p), 2))
                )
                f = read(prim["indices"], "SCALAR").reshape(-1, 3)[:, ::-1]
                yield mat, np.column_stack((p, n, uv)), f

        self._iris = next(v for part, v, _ in baked() if part == yyb.IRIS)
        meshes = list(baked() if geometry is None else geometry)
        v, f = self.pack_meshes(meshes, len(layouts))
        self._buffers = (v, f, torch.tensor(layouts, dtype=torch.int32), pixels)
        self.device = device
        self.anchor_eyes(meshes)
        self.vertices, self.faces, self.layouts, self.atlas = [
            a.to(device) for a in self._buffers
        ]
        self.properties = torch.tensor(data, device=device, dtype=torch.float32)
        self.update_tangents(v, f)
        self.apply_settings(settings)

    @staticmethod
    def pack_meshes(geometry: Iterable[Mesh], materials: int) -> tuple[Tensor, Tensor]:
        verts: list[Array] = []
        faces: list[Array] = []
        count = 0
        for mat, vertices, f in geometry:
            if not 0 <= mat < materials:
                raise ValueError(f"Unknown material {mat}")
            if (
                vertices.shape[1:] != (8,)
                or f.shape[1:] != (3,)
                or not len(f)
                or f.dtype.kind not in "iu"
                or f.min() < 0
            ):
                raise ValueError(f"Invalid topology for material {mat}")
            if f.max() >= len(vertices) or count + len(vertices) > 2**31 - 1:
                raise ValueError("Triangle index outside vertex array")
            faces.append(np.column_stack((f + count, np.full(len(f), mat))))
            verts.append(vertices)
            count += len(vertices)
        if not faces:
            raise ValueError("No visible meshes")
        v = torch.from_numpy(np.concatenate(verts).astype("f4"))
        f = torch.from_numpy(np.concatenate(faces).astype("i4"))
        if not torch.isfinite(v).all():
            raise ValueError("Nonfinite vertex data")
        return v, f

    def anchor_eyes(self, geometry: list[Mesh]) -> None:
        """Place the corneas on the iris mesh, or on the asset's own iris if this geometry has another one."""
        own = self._iris
        left = own[:, 0] >= (own[:, 0].min() + own[:, 0].max()) / 2
        irises = [v for part, v, _ in geometry if part == yyb.IRIS]
        self.eyes_tracked = (
            len(irises) == 1
            and len(irises[0]) == len(own)
            and np.allclose(irises[0][:, 6:8], own[:, 6:8], atol=1e-5)
        )
        p = (irises[0] if self.eyes_tracked else own)[:, :2].astype(np.float64)
        xy = np.stack([p[~left].mean(0), p[left].mean(0)]) + yyb.CORNEA_OFFSET
        self.eyes = torch.tensor(xy, dtype=torch.float32, device=self.device)

    def update_geometry(self, geometry: Iterable[Mesh]) -> bool:
        """Return whether existing native buffers can be refitted in place."""
        geometry = list(geometry)
        self.anchor_eyes(geometry)
        v, f = self.pack_meshes(geometry, len(self.properties))
        old, faces, layouts, atlas = self._buffers
        same = old.shape == v.shape and torch.equal(faces, f)
        if same:
            old.copy_(v)
            if self.device.type != "cpu":
                self.vertices.copy_(v)
        else:
            self._buffers = (v, f, layouts, atlas)
            self.vertices, self.faces = v.to(self.device), f.to(self.device)
        self.update_tangents(v, f)
        return same

    def update_tangents(self, v: Tensor, f: Tensor) -> None:
        # Smooth +V tangent for the hair response. Handle UV seams at load time.
        a, b, c = v[f[:, :3]].unbind(1)
        e, d = b - a, c - a
        det = e[:, 6:7] * d[:, 7:8] - e[:, 7:8] * d[:, 6:7]
        along = (d[:, :3] * e[:, 6:7] - e[:, :3] * d[:, 6:7]) * det.sign()
        tangents = torch.zeros_like(v[:, :3])
        for col in range(3):
            tangents.index_add_(0, f[:, col].long(), F.normalize(along))
        self.tangents = F.normalize(tangents).to(self.device)

    def apply_settings(self, settings: Settings) -> None:
        self.settings = settings
        emission = torch.zeros(len(self.properties), 3)
        emission[list(yyb.CYAN_GLOW)] = torch.tensor(settings.cyan_emission)
        emission[list(yyb.PINK_GLOW)] = torch.tensor(settings.pink_emission)
        emission[list(yyb.STAND_GLOW)] = torch.tensor(settings.stand_emission)
        self.emission = (emission * settings.emission_power).to(self.device)

    @staticmethod
    def world(p: Array) -> Array:
        return p * [1200.0, -1200.0, 1200.0] + [617.0, 2220.0, 0.0]

    def cpu_buffers(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """CPU ABI: float32 V×8, int32 F×4, int32 M×3, uint8 P×4."""
        return self._buffers

    def texture(self, mat: Tensor, uv: Tensor) -> Tensor:
        offset, w, h = self.layouts[mat].unbind(1)
        # Bilinear, repeat, encoded RGB to approximate linear. Integer addressing
        # stays exact even when the concatenated atlas exceeds 2**24 texels.
        x, y = (uv - uv.floor()).unbind(1)
        x, y = x * (w - 1), y * (h - 1)
        ix, iy = x.int().minimum(w - 2), y.int().minimum(h - 2)
        a = offset + iy * w + ix
        idx = torch.stack((a, a + 1, a + w, a + w + 1), 1)
        tl, tr, bl, br = self.atlas[idx][:, :, :3].float().unbind(1)
        t = (x - ix)[:, None]
        rgb = torch.lerp(
            torch.lerp(tl, tr, t), torch.lerp(bl, br, t), (y - iy)[:, None]
        )
        return (rgb / 255).square()

    def surface(self, ids: Tensor, hit: Tensor, direction: Tensor) -> Surface:
        tri = self.faces[ids]
        mat = tri[:, 3]
        u, v = hit[:, :2].unbind(1)
        weight = torch.stack((1 - u - v, u, v), 1).unsqueeze(2)
        xyz = (self.vertices[tri[:, :3]] * weight).sum(1)
        n = F.normalize(xyz[:, 3:6])
        n = torch.where((n * direction).sum(1, keepdim=True) > 0, -n, n)
        t = (self.tangents[tri[:, :3]] * weight).sum(1)
        t = F.normalize(t - n * (n * t).sum(1, keepdim=True))
        props = self.properties[mat]
        base = self.texture(mat, xyz[:, 6:8]) * props[:, :3]
        emission = self.emission[mat] * (0.72 + 0.28 * base)
        return Surface(xyz[:, :3], n, t, base, mat[:, None], props[:, 3:4], emission)
