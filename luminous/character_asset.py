"""Writes the character as a self-contained GLB: materials and textures for every render, and a static pose.

The pose is the PMX bind pose on a display stand. Nothing is simulated and no motion is read.
Animated renders replace the geometry and use only the materials.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from luminous import yyb
from luminous.pmx import PmxModel, read_pmx

Array = npt.NDArray[Any]

# Luminous units are 1200 to the metre and 108 to the PMX unit, with y down. glTF is in metres with y up.
PMX_UNIT, PMX_ORIGIN = 108.0, np.array([681.0, 2241.0, 0.0])
METRE, ORIGIN = 1200.0, np.array([617.0, 2220.0, 0.0])
FLIP_Y = np.array([1.0, -1.0, 1.0])
STAND_CENTER, STAND_BACK, STAND_WIDTH = 617.0, -65.0, 390.0
# The full view: centre of the picture and eye distance, and the visible width.
CAMERA, CAMERA_WIDTH, CAMERA_HEIGHT = np.array([696.0, 1209.0, 4000.0]), 1700.0, 2550.0


@dataclass(frozen=True)
class Part:
    name: str
    vertices: Array  # [vertex, 8]: Luminous position, normal, UV
    triangles: Array  # [triangle, 3]
    roughness: float
    color: yyb.Color | None = None  # linear; None takes the texture
    texture: Path | None = None


def used_textures(model: PmxModel) -> list[str]:
    """Texture files the materials name, in order of first use.
    Raises ValueError if this is not the supported character or a material has no texture."""
    names = tuple(material.name for material in model.materials)
    if names != yyb.NAMES:
        raise ValueError("The materials are not those of YYB Hatsune Miku 10th v1.02, the only character Luminous knows")
    if untextured := [m.name for m in model.materials if m.texture < 0]:
        raise ValueError(f"Materials without a texture: {', '.join(untextured)}")
    return list(dict.fromkeys(model.textures[m.texture] for m in model.materials))


def write_character(pmx: Path, out: Path) -> None:
    """Raises ValueError for another character and FileNotFoundError for a missing texture."""
    model = read_pmx(pmx)
    used_textures(model)
    writer = _GlbWriter()
    character = [writer.part(k, part) for k, part in enumerate(_character_parts(model, pmx.parent))]
    stand = [writer.part(yyb.STAND + k, part) for k, part in enumerate(_stand_parts())]
    writer.write(out, {"YYB 10th": character, "Stand": stand})


# ---------------------------------------------------------------------------
# Geometry


def _character_parts(model: PmxModel, folder: Path) -> Iterator[Part]:
    axes = np.array([1.0, -1.0, -1.0])  # PMX looks along -z, Luminous along +z
    position, normal = model.position * axes * PMX_UNIT + PMX_ORIGIN, _unit(model.normal * axes)
    for material, look in zip(model.materials, yyb.MATERIALS):
        used, triangles = np.unique(model.triangles[material.triangles], return_inverse=True)
        yield Part(material.name, np.column_stack((position[used], normal[used], model.uv[used])), triangles.reshape(-1, 3), look.roughness,
                   texture=folder / model.textures[material.texture])


def _stand_parts() -> Iterator[Part]:
    angle = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    across = np.linspace(0, 1, 12)[:, None]
    surfaces: list[tuple[Array, yyb.Color, float]] = []
    for disc in yyb.DISCS:
        rim = np.stack((disc.radius * np.sin(angle), disc.depth * np.cos(angle), STAND_WIDTH * np.cos(angle)), -1)
        center = np.array([STAND_CENTER, disc.top, STAND_BACK])
        surfaces.append((center + across[:, None] * rim, disc.color, disc.roughness))
        surfaces.append((center + rim + across[:, None] * np.array([0, disc.height, 0]), disc.color, disc.roughness))
    surfaces += [(_ring(ring), ring.color, ring.roughness) for ring in yyb.RINGS]
    for k, (points, color, roughness) in enumerate(surfaces):
        vertices, triangles = _closed_strip(points)
        yield Part(f"Stand.{k:02}", vertices, triangles, roughness, color)


def _ring(ring: yyb.StandRing) -> Array:
    """[along, around, 3] a tube along an ellipse on the stand."""
    along = np.linspace(0, 2 * np.pi, 480)
    path = np.array([STAND_CENTER, 2215.0, STAND_BACK]) + ring.radius * np.stack((np.sin(along), 0.133 * np.cos(along), 0.93 * np.cos(along)), -1)
    tangent = _unit(np.stack((np.cos(along), -0.133 * np.sin(along), -0.93 * np.sin(along)), -1))
    side = _unit(np.cross(tangent, [0.0, 0.0, 1.0]))
    up = _unit(np.cross(side, tangent))
    around = np.linspace(0, 2 * np.pi, 10, endpoint=False)[None, :, None]
    return path[:, None] + ring.thickness * (np.cos(around) * side[:, None] + np.sin(around) * up[:, None])


def _closed_strip(points: Array) -> tuple[Array, Array]:
    """Vertices [n, 8] and triangles of a grid [row, column, 3] whose columns close into a loop."""
    rows, columns = points.shape[:2]
    normal = _unit(np.cross(np.roll(points, -1, 1) - np.roll(points, 1, 1), np.gradient(points, axis=0)))
    index = np.arange(rows * columns).reshape(rows, columns)
    a = index[:-1]
    b = np.roll(a, -1, 1)
    triangles = np.stack((a, b, a + columns, b, b + columns, a + columns), -1).reshape(-1, 3)
    return np.concatenate((points, normal, np.zeros((rows, columns, 2))), -1).reshape(-1, 8), triangles


def _unit(v: Array) -> Array:
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))


# ---------------------------------------------------------------------------
# File


def _metres(points: Array) -> Array:
    return (points - ORIGIN) * FLIP_Y / METRE


class _GlbWriter:
    """Collects one flat glTF 2.0 document with everything in a single binary chunk."""

    def __init__(self) -> None:
        self.lists: dict[str, list[dict[str, Any]]] = {key: [] for key in (
            "nodes", "meshes", "materials", "accessors", "bufferViews", "images", "textures")}
        self.blob = bytearray()
        self.textures: dict[Path, int] = {}

    def add(self, key: str, **value: Any) -> int:
        self.lists[key].append(value)
        return len(self.lists[key]) - 1

    def data(self, raw: bytes) -> int:
        index = self.add("bufferViews", buffer=0, byteOffset=len(self.blob), byteLength=len(raw))
        self.blob.extend(raw + bytes(-len(raw) % 4))
        return index

    def attribute(self, values: Array, kind: str) -> int:
        array = np.asarray(values, "<u4" if kind == "SCALAR" else "<f4")
        bounds = dict(min=array.min(0).tolist(), max=array.max(0).tolist()) if kind == "VEC3" else {}
        return self.add("accessors", bufferView=self.data(array.tobytes()), count=len(array),
                        componentType=5125 if kind == "SCALAR" else 5126, type=kind, **bounds)

    def texture(self, path: Path) -> int:
        if path not in self.textures:
            image = self.add("images", name=path.name, mimeType="image/png", bufferView=self.data(path.read_bytes()))
            self.textures[path] = self.add("textures", source=image)
        return self.textures[path]

    def part(self, number: int, part: Part) -> int:
        surface: dict[str, Any] = dict(metallicFactor=0.0, roughnessFactor=part.roughness)
        material: dict[str, Any] = dict(pbrMetallicRoughness=surface, doubleSided=True)
        attributes = dict(POSITION=self.attribute(_metres(part.vertices[:, :3]), "VEC3"),
                          NORMAL=self.attribute(part.vertices[:, 3:6] * FLIP_Y, "VEC3"))
        extras = dict(luminousPart=number)
        if part.texture is not None:
            look = yyb.MATERIALS[number]
            attributes["TEXCOORD_0"] = self.attribute(part.vertices[:, 6:8], "VEC2")
            surface["baseColorTexture"] = dict(index=self.texture(part.texture))
            if look.blend:
                material["alphaMode"] = "BLEND"
            if number == yyb.PAINTED_SHADOW:
                surface["baseColorFactor"] = [1, 1, 1, 0]
            if look.glow:
                material.update(emissiveTexture=surface["baseColorTexture"], emissiveFactor=list(look.glow))
        else:
            assert part.color is not None
            surface["baseColorFactor"] = [*part.color, 1]
        # The mirrored y axis turns every triangle around.
        primitive = dict(attributes=attributes, indices=self.attribute(part.triangles[:, ::-1].ravel(), "SCALAR"),
                         material=self.add("materials", name=part.name, **material))
        return self.add("nodes", name=part.name, mesh=self.add("meshes", name=part.name, primitives=[primitive]), extras=extras)

    def write(self, path: Path, groups: dict[str, list[int]]) -> None:
        roots = [self.add("nodes", name=name, children=children) for name, children in groups.items()]
        roots.append(self.add("nodes", name="Full", camera=0, translation=_metres(CAMERA).tolist()))
        camera = dict(name="Full", type="orthographic", orthographic=dict(
            xmag=CAMERA_WIDTH / 2 / METRE, ymag=CAMERA_HEIGHT / 2 / METRE, znear=0.01, zfar=10))
        document = dict(asset=dict(version="2.0", generator="Luminous Studio"), scene=0, scenes=[dict(name="Character", nodes=roots)],
                        cameras=[camera], buffers=[dict(byteLength=len(self.blob))], **self.lists)
        text = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
        text += b" " * (-len(text) % 4)
        with path.open("wb") as file:
            file.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(self.blob)))
            for kind, chunk in ((b"JSON", text), (b"BIN\0", bytes(self.blob))):
                file.write(struct.pack("<I4s", len(chunk), kind) + chunk)
