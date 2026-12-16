"""The rendered garment, carried by the simulated sheets. Needs no solver, so playback and metrics use it on stored runs."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from lms.geometry import vertex_normals


@dataclass
class Embedding:
    """Rendered vertices carried by the sheets."""

    tri: Tensor  # [vertex] sheet triangle
    bary: Tensor  # [vertex, 3]
    offset: Tensor  # [vertex] metres along the blended sheet normal


def render_positions(arrays: dict[str, Tensor], position: int | slice = slice(None)) -> Tensor:
    """Rendered garment vertices [..., vertex, 3] in world metres, from playback_arrays.
    position is a place in the run's frame list, or a slice for a batch of frames."""
    x = arrays["garment_x"][position].double() + arrays["garment_origin"][position].double()[..., None, :]
    ride = Embedding(arrays["garment_embed_tri"], arrays["garment_embed_bary"].double(), arrays["garment_embed_offset"].double())
    return embedded_positions(x, arrays["garment_tri"], ride)


def embedded_positions(x: Tensor, tri: Tensor, embedding: Embedding) -> Tensor:
    """Rendered vertices [..., vertex, 3] carried by sheets at x [..., sheet vertex, 3], in the same space.

    The offset follows a blend of the sheet's vertex normals, which is continuous across folds.
    Face normals would tear the offset inner shell apart at every pleat."""
    return _blend(x, tri, embedding) + embedding.offset[:, None] * blended_normals(x, tri, embedding)


def blended_normals(x: Tensor, tri: Tensor, embedding: Embedding) -> Tensor:
    """Unit offset direction of each rendered vertex."""
    n = _blend(vertex_normals(x, tri), tri, embedding)
    return n / torch.linalg.vector_norm(n, dim=-1, keepdim=True).clamp_min(1e-18)


def _blend(values: Tensor, tri: Tensor, embedding: Embedding) -> Tensor:
    corners = tri.long()[embedding.tri.long()]
    return (values[..., corners, :] * embedding.bary[:, :, None]).sum(-2)
