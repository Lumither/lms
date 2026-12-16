"""Quaternions (w, x, y, z), rotation matrices and eased poses.

Functions take any leading batch dimensions, keep dtype and device, and are differentiable
except where a rotation's representation is not: at the sign flip and at half turns.
"""

from __future__ import annotations

import torch
from torch import Tensor


def qmul(a: Tensor, b: Tensor) -> Tensor:
    """Hamilton product."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw), -1)


def qconj(q: Tensor) -> Tensor:
    return q * q.new_tensor([1.0, -1, -1, -1])


def quaternion_matrices(q: Tensor) -> Tensor:
    """Rotation matrices [..., 3, 3] of unit quaternions [..., 4]."""
    w, x, y, z = q.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1).unflatten(-1, (3, 3))


def matrix_quaternions(R: Tensor) -> Tensor:
    """Unit quaternions [..., 4] with w >= 0 of rotation matrices [..., 3, 3].

    Shepperd's method: each rotation is solved from its largest component, which keeps the division well conditioned."""
    flat = R.reshape(-1, 3, 3)
    diagonal = flat.diagonal(dim1=-2, dim2=-1)
    trace = diagonal.sum(-1)
    largest = torch.where(trace > 0, 0, 1 + diagonal.argmax(-1))  # 0: w, else the axis
    out = flat.new_zeros(len(flat), 4)
    for case in range(4):
        chosen = torch.nonzero(largest == case)[:, 0]
        if not len(chosen):
            continue
        m = flat[chosen]
        if case == 0:
            s = 2 * torch.sqrt(1 + trace[chosen])
            q = (s / 4, (m[:, 2, 1] - m[:, 1, 2]) / s, (m[:, 0, 2] - m[:, 2, 0]) / s, (m[:, 1, 0] - m[:, 0, 1]) / s)
        else:
            i = case - 1
            j, k = (i + 1) % 3, (i + 2) % 3
            s = 2 * torch.sqrt(1 + m[:, i, i] - m[:, j, j] - m[:, k, k])
            parts = {0: (m[:, k, j] - m[:, j, k]) / s, 1 + i: s / 4, 1 + j: (m[:, j, i] + m[:, i, j]) / s,
                     1 + k: (m[:, k, i] + m[:, i, k]) / s}
            q = tuple(parts[c] for c in range(4))
        out = out.index_copy(0, chosen, torch.stack(q, -1))
    out = out / torch.linalg.vector_norm(out, dim=-1, keepdim=True)
    return torch.where(out[:, :1] < 0, -out, out).reshape(*R.shape[:-2], 4)


def continuous(q: Tensor) -> Tensor:
    """Flip signs along the first dimension so that neighbouring quaternions lie in the same half space."""
    flips = torch.where((q[1:] * q[:-1]).sum(-1, keepdim=True) < 0, -1.0, 1.0).to(q.dtype)
    return torch.cat((q[:1], q[1:] * torch.cumprod(flips, 0)))


def transport(a: Tensor, b: Tensor) -> Tensor:
    """Smallest rotations [..., 3, 3] taking unit vectors a to unit vectors b: parallel transport along a polyline."""
    v = torch.linalg.cross(a, b)
    c = (a * b).sum(-1)[..., None, None]
    K = skew(v)
    eye = torch.eye(3, dtype=a.dtype, device=a.device)
    # Opposite vectors have no smallest rotation: take a half turn about any perpendicular axis.
    x = torch.where(a[..., :1].abs() < 0.9, a.new_tensor([1.0, 0, 0]), a.new_tensor([0, 1.0, 0]))
    axis = torch.linalg.cross(a, x)
    axis = axis / torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
    half_turn = 2 * axis[..., None] * axis[..., None, :] - eye
    opposite = c < -1 + 1e-12
    return torch.where(opposite, half_turn, eye + K + K @ K / torch.where(opposite, 1.0, 1 + c))


def skew(v: Tensor) -> Tensor:
    """Matrices [..., 3, 3] with skew(v) @ u = v x u."""
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).unflatten(-1, (3, 3))


def aimed_frames(y: Tensor, x: Tensor) -> Tensor:
    """Orthonormal frames [..., 3, 3] with columns x, y, z from a bone axis y and a lateral hint x."""
    y = y / torch.linalg.vector_norm(y, dim=-1, keepdim=True)
    x = x - y * (x * y).sum(-1, keepdim=True)
    x = x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.stack((x, y, torch.linalg.cross(x, y)), -1)


def powers(q: Tensor, t: Tensor | float) -> Tensor:
    """q^t: the fraction t of each rotation, along the shorter way. t broadcasts against q[..., 0]."""
    q = torch.where(q[..., :1] < 0, -q, q)
    angle = 2 * torch.arccos(q[..., 0].clamp(-1, 1))
    s = torch.sin(angle / 2)[..., None]
    axis = torch.where(s.abs() > 1e-9, q[..., 1:] / s.clamp_min(1e-12), 0.0)
    h = t * angle / 2
    return torch.cat((torch.cos(h)[..., None], axis * torch.sin(h)[..., None]), -1)


def blend_matrices(M: Tensor, pivots: Tensor, t: Tensor | float) -> Tensor:
    """Transforms [..., 3 or 4, 4] eased from the identity (t = 0) to M (t = 1).

    The rotation turns about each pivot [..., 3], which moves on a straight line from its rest to its posed position.
    M may scale uniformly. t broadcasts against M's batch dimensions."""
    R = M[..., :3, :3]
    t = torch.as_tensor(t, dtype=M.dtype, device=M.device)
    scale = torch.linalg.vector_norm(R[..., 0], dim=-1)
    turn = quaternion_matrices(powers(matrix_quaternions(R / scale[..., None, None]), t)) * (1 + t * (scale - 1))[..., None, None]
    posed = (R @ pivots[..., None])[..., 0] + M[..., :3, 3]
    head = pivots + t[..., None] * (posed - pivots)
    top = torch.cat((turn, (head - (turn @ pivots[..., None])[..., 0])[..., None]), -1)
    return torch.cat((top, M[..., 3:, :].expand(*top.shape[:-2], M.shape[-2] - 3, 4)), -2)


def ease(t: float) -> float:
    return t * t * (3 - 2 * t)
