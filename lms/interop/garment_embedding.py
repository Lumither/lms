"""Rendered garment positions from a run's arrays, for playback.

physics.cloth.embedding.render_positions is the batched version for measurement; tests/test_interop.py compares the two.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def render_positions(arrays: dict[str, Any], position: int) -> Array:
    """World positions [vertex, 3] at a position in the run's frame list, from its garment_ arrays."""
    x = arrays["garment_x"][position].astype(np.float64) + arrays["garment_origin"][position].astype(np.float64)
    tri, bary = arrays["garment_tri"], arrays["garment_embed_bary"]
    corners = tri[arrays["garment_embed_tri"]]
    return _blend(x, corners, bary) + arrays["garment_embed_offset"][:, None] * _unit(_blend(_vertex_normals(x, tri), corners, bary))


def _blend(values: Array, corners: npt.NDArray[np.int32], bary: Array) -> Array:
    return bary[:, :1] * values[corners[:, 0]] + bary[:, 1:2] * values[corners[:, 1]] + bary[:, 2:] * values[corners[:, 2]]


def _vertex_normals(x: Array, tri: npt.NDArray[np.int32]) -> Array:
    face = np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]])
    out = np.zeros_like(x)
    for k in range(3):
        np.add.at(out, tri[:, k], face)
    return _unit(out)


def _unit(v: Array) -> Array:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-18)
