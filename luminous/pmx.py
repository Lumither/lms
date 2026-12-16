"""Reads the rendered part of a PMX 2.0 model: vertices, triangles, textures and materials.

Bones, morphs and physics are MMD Tools' business and are not read.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

# Bytes of skinning data after the deform type, for two-byte bone indices: BDEF1, BDEF2, BDEF4, SDEF, QDEF.
DEFORM_BONES, DEFORM_FLOATS = (1, 2, 4, 2, 4), (0, 1, 4, 10, 4)


@dataclass(frozen=True)
class PmxMaterial:
    name: str
    texture: int  # index into PmxModel.textures, -1 without one
    triangles: slice  # of PmxModel.triangles


@dataclass(frozen=True)
class PmxModel:
    """In the bind pose, in PMX units: y up, the character facing -z."""

    position: npt.NDArray[np.float64]  # [vertex, 3]
    normal: npt.NDArray[np.float64]  # [vertex, 3]
    uv: npt.NDArray[np.float64]  # [vertex, 2]
    triangles: npt.NDArray[np.int32]  # [triangle, 3]
    textures: tuple[str, ...]  # relative to the model's folder, with forward slashes
    materials: tuple[PmxMaterial, ...]


class _Cursor:
    def __init__(self, data: bytes) -> None:
        self.data, self.at = data, 0

    def read(self, layout: str) -> tuple:
        values = struct.unpack_from("<" + layout, self.data, self.at)
        self.at += struct.calcsize("<" + layout)
        return values

    def text(self, encoding: str) -> str:
        (size,) = self.read("i")
        self.at += size
        return self.data[self.at - size : self.at].decode(encoding)


def read_pmx(path: Path) -> PmxModel:
    """Raises ValueError for a file that is not PMX 2.0 or is cut short."""
    try:
        return _read(_Cursor(path.read_bytes()))
    except (struct.error, UnicodeDecodeError, IndexError) as error:
        raise ValueError(f"{path.name} is not a readable PMX file: {error}") from None


def _read(c: _Cursor) -> PmxModel:
    if c.read("4sf") != (b"PMX ", 2.0):
        raise ValueError("Expected a PMX 2.0 file")
    count, *sizes = c.read("B8B")
    if count != 8:
        raise ValueError("Unexpected PMX header")
    utf8, extra_uv, vertex_size, texture_size, _, bone_size, _, _ = sizes
    encoding = "utf-8" if utf8 else "utf-16le"
    for _ in range(4):  # names and comments
        c.text(encoding)

    (vertices,) = c.read("i")
    starts = np.empty(vertices, np.int64)
    fixed = 32 + 16 * extra_uv
    deform = [1 + bone_size * bones + 4 * floats + 4 for bones, floats in zip(DEFORM_BONES, DEFORM_FLOATS)]
    for i in range(vertices):
        starts[i] = c.at
        c.at += fixed + deform[c.data[c.at + fixed]]
    raw = np.frombuffer(c.data, np.uint8)
    vertex = raw[starts[:, None] + np.arange(32)].copy().view("<f4").astype(np.float64)

    (corners,) = c.read("i")
    index = {1: "<u1", 2: "<u2", 4: "<i4"}[vertex_size]
    triangles = np.frombuffer(c.data, index, corners, c.at).astype(np.int32).reshape(-1, 3)
    c.at += corners * vertex_size

    textures = tuple(c.text(encoding).replace("\\", "/") for _ in range(c.read("i")[0]))
    texture_index = {1: "b", 2: "h", 4: "i"}[texture_size]
    materials, first = [], 0
    for _ in range(c.read("i")[0]):
        name = c.text(encoding)
        c.text(encoding)
        c.at += 4 * 11 + 1 + 4 * 5  # colours, flags, outline
        texture, _, _, shared_toon = c.read(f"{texture_index}{texture_index}BB")
        c.at += 1 if shared_toon else texture_size
        c.text(encoding)
        size = c.read("i")[0] // 3
        materials.append(PmxMaterial(name, texture, slice(first, first + size)))
        first += size
    if first != len(triangles) or triangles.max(initial=-1) >= vertices:
        raise ValueError("The materials do not cover the triangles")
    return PmxModel(vertex[:, :3], vertex[:, 3:6], vertex[:, 6:8], triangles, textures, tuple(materials))
