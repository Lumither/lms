"""Elastic rods for hair and tie, in the two forms the native solver takes.

A RodChain couples particles and per-segment orientations by Gauss-Seidel (hair.model = "rod").
A RodTree replaces the particles by rigid segments solved together on the whole tree (hair.model or tie.model = "tree"/"rod").
Field names are the native struct's, see csrc/bones.cpp. Reals are float64 and indices int32.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from lms.motion.rotations import matrix_quaternions, qconj, qmul, transport
from lms.physics.guides import Guides
from lms.physics.parameters import Params

REAL = torch.float64


@dataclass
class RodChain:
    rod: Tensor  # [rod, 2] particles
    rod_source: Tensor  # [rod] source bone a segment would follow rigidly
    rod_rest_q: Tensor  # [rod, 4] material frames at rest, z along the segment
    rod_q: Tensor
    rod_omega: Tensor
    rod_data: Tensor  # [rod, 4] rest length, inverse inertia, stretch-shear compliance, angular drag
    rod_k0: Tensor  # [rod, 4] kinematic targets at the frame's start and end
    rod_k1: Tensor
    bend: Tensor  # [bend, 2] rods
    bend_data: Tensor  # [bend, 6] rest Darboux vector, then compliance about x, y (bend) and z (twist)
    bend_rest0: Tensor  # the authored rest Darboux vectors


@dataclass
class RodTree:
    """Rigid segments ("bodies"), the joints between them and the order in which the tree is eliminated."""

    body_end: Tensor  # [body, 2] particles
    body_rest_q: Tensor
    body_x: Tensor  # [body, 3] centres
    body_v: Tensor
    body_q: Tensor
    body_omega: Tensor
    body_data: Tensor  # [body, 7] inverse mass, half length, inverse inertia x y z, drag, angular drag
    body_k0: Tensor  # [body, 7] kinematic pose (x, q) at the frame's start and end
    body_k1: Tensor
    joint: Tensor  # [joint, 2] parent body, child body
    joint_data: Tensor  # [joint, 9], see rod_tree
    joint_rest0: Tensor  # the authored rest Darboux vectors
    node: Tensor  # [node, 3] 0 body or 1 joint, its index, parent node; children before parents
    segment_body: Tensor  # [segment] body of a collision segment or -1
    volume: Tensor  # [n, 2] bodies on neighbouring strands
    volume_data: Tensor  # [n, 2] rest distance, compliance


def rod_chain(g: Guides, rest: Tensor, inverse_mass: Tensor, world_rotation: Tensor, p: Params) -> RodChain:
    """Rest material frames by parallel transport from each root, compliances from EI, GJ and EA.

    rest [particle, 3] is world metres. Model: Kugelstadt and Schoemer 2016, "Position and Orientation Based Cosserat Rods"."""
    nr = len(g.rods)
    rod = torch.tensor([(r.a, r.b) for r in g.rods], dtype=torch.int32).reshape(-1, 2)
    ends = rod.long()
    along = rest[ends[:, 1]] - rest[ends[:, 0]]
    length = torch.linalg.vector_norm(along, dim=1)
    d3 = along / length[:, None]
    frames = torch.zeros(nr, 3, 3, dtype=REAL)
    parent = {f: e for e, f in g.bends}
    for e in range(nr):  # parents come first
        if e in parent:
            previous = frames[parent[e]]
            d1 = transport(previous[:, 2], d3[e]) @ previous[:, 0]
        else:
            d1 = world_rotation @ g.rod_lateral.get(e, torch.tensor([1.0, 0, 0], dtype=REAL))
        d1 = d1 - d3[e] * (d1 @ d3[e])
        d1 = d1 / torch.linalg.vector_norm(d1)
        frames[e] = torch.stack((d1, torch.linalg.cross(d3[e], d1), d3[e]), -1)
    rest_q = matrix_quaternions(frames)
    kinematic = (inverse_mass[ends] == 0).all(1)
    m = p.rod_density * length
    inertia = m * (3 * p.rod_radius**2 + length**2) / 12
    data = torch.stack((length, torch.where(kinematic, 0.0, 1 / (4 * inertia)),
                        1 / (p.rod_stretch * length),  # the row is a strain
                        torch.full_like(length, p.rod_angular_drag)), 1)
    bend = torch.tensor(g.bends, dtype=torch.int32).reshape(-1, 2)
    e, f = bend.long().unbind(1)
    stiffness = _tapered(p.rod_bend, p.rod_bend_tip, _joint_fraction(g, e, f))
    softness = 0.5 * (length[e] + length[f]) / (4 * stiffness)
    bend_data = torch.cat((qmul(qconj(rest_q[e]), rest_q[f])[:, 1:],
                           torch.stack((softness, softness, softness / p.rod_twist), 1)), 1)
    return RodChain(rod, torch.tensor([g.source[r.a] for r in g.rods], dtype=torch.long), rest_q, rest_q.clone(),
                    torch.zeros(nr, 3, dtype=REAL), data, rest_q.clone(), rest_q.clone(), bend, bend_data, bend_data[:, :3].clone())


def rod_tree(g: Guides, chain: RodChain, segment_ends: Tensor, rest: Tensor, inverse_mass: Tensor, p: Params) -> RodTree:
    """Rigid-segment bodies and joints for the direct tree solver. Empty unless a part uses it.

    joint_data[k] holds the rest Darboux vector (1/m), then six compliances:
    three for the gap between the segment ends and three for bending about x, y and twist about z.
    XPBD reads a compliance as the inverse Hessian of the energy in the constraint's own units,
    so the gap (m) and the Darboux vector (1/m) need different powers of the joint length l:

        gap     E = EA gap^2 / (2 l)      compliance l / EA        (m/N)
        bending E = EI l (dOmega)^2 / 2   compliance 1 / (EI l)    (1/(N m^3))

    A strain row (gap / l) would take 1 / (EA l) instead, as in rod_chain.
    Using that for the gap made 2.5 cm joints 1600 times too soft;
    tests/test_rods.py compares the result with beam theory.

    Model: Deul, Kugelstadt, Weiler, Bender 2018, "Direct Position-Based Solver for Stiff Rods",
    https://animation.rwth-aachen.de/media/papers/2018-CGF-Rods.pdf.
    From the paper: rigid segments, the discrete Darboux vector (Eq. 7) and the combined joint (Eq. 23).
    Derived here: both powers of l.
    The paper's discrete energy (Eq. 8) omits the length that its integral (Eq. 5) implies,
    and it sets the gap compliance by hand to 1e-8..1e-10 for conditioning (after Eq. 24)."""
    used = p.hair_model == "tree" or (p.tie and p.tie_model == "rod")
    ends = chain.rod if used else chain.rod[:0]
    nb = len(ends)
    is_tie = torch.tensor([r.material == "tie" for r in g.rods[:nb]], dtype=torch.bool)

    def by_part(tie: float, hair: float) -> Tensor:
        return torch.where(is_tie, torch.tensor(tie, dtype=REAL), hair)

    a, b = rest[ends[:, 0].long()], rest[ends[:, 1].long()]
    length = torch.linalg.vector_norm(b - a, dim=1)
    kinematic = (inverse_mass[ends.long()] == 0).all(1)
    m = by_part(p.tie_density, p.rod_density) * length
    radius = by_part(p.tie_inertia_radius, p.rod_radius)
    across = torch.where(kinematic, 0.0, 12 / (m * (3 * radius**2 + length**2)))  # inverse inertia
    along = torch.where(kinematic, 0.0, 2 / (m * radius**2))
    data = torch.stack((torch.where(kinematic, 0.0, 1 / m), 0.5 * length, across, across, along, by_part(p.tie_drag, p.hair_drag),
                        by_part(p.tie_angular_drag, p.rod_angular_drag)), 1)
    centre, rest_q = 0.5 * (a + b), chain.rod_rest_q[:nb].clone()
    pose = torch.cat((centre, rest_q), 1)

    joint = chain.bend.clone() if used else chain.bend[:0]
    e, f = joint.long().unbind(1)
    lbar = 0.5 * (length[e] + length[f])
    r = qmul(qconj(rest_q[e]), rest_q[f])
    r = torch.where(r[:, :1] < 0, -r, r)
    stiffness = _tapered(by_part(p.tie_bend, p.rod_bend)[e], by_part(p.tie_bend_tip, p.rod_bend_tip)[e], _joint_fraction(g, e, f))
    gap = lbar / by_part(p.tie_stretch, p.rod_stretch)[e]
    bending = 1 / (stiffness * lbar)
    twisting = 1 / (stiffness * by_part(p.tie_twist, p.rod_twist)[e] * lbar)
    joint_data = torch.cat((2 * r[:, 1:] / lbar[:, None], torch.stack((gap, gap, gap, bending, bending, twisting), 1)), 1)

    body_of = {tuple(pair): k for k, pair in enumerate(ends.tolist())}
    starts_at = {i: k for k, (i, _) in enumerate(ends.tolist())}
    spacing = [(starts_at[s.a], starts_at[s.b], s.compliance) for s in g.edges
               if s.kind == "volume" and s.a in starts_at and s.b in starts_at]
    volume = torch.tensor([(i, j) for i, j, _ in spacing], dtype=torch.int32).reshape(-1, 2)
    apart = torch.linalg.vector_norm(a[volume[:, 0].long()] - a[volume[:, 1].long()], dim=1)
    return RodTree(
        body_end=ends.clone(), body_rest_q=rest_q, body_x=centre, body_v=torch.zeros(nb, 3, dtype=REAL), body_q=rest_q.clone(),
        body_omega=torch.zeros(nb, 3, dtype=REAL), body_data=data, body_k0=pose, body_k1=pose.clone(),
        joint=joint, joint_data=joint_data, joint_rest0=joint_data[:, :3].clone(),
        node=_elimination_order(joint.tolist(), kinematic.tolist()),
        segment_body=torch.tensor([body_of.get(tuple(pair), -1) for pair in segment_ends.tolist()], dtype=torch.int32),
        volume=volume, volume_data=torch.stack((apart, torch.tensor([c for _, _, c in spacing], dtype=REAL)), 1))


def _joint_fraction(g: Guides, e: Tensor, f: Tensor) -> Tensor:
    """Arc position of the joints between rods e and f."""
    fraction = torch.tensor([r.fraction for r in g.rods], dtype=REAL)
    return 0.5 * (fraction[e] + fraction[f])


def _tapered(root: float | Tensor, tip: float | Tensor, fraction: Tensor) -> Tensor:
    """Bending stiffness that falls geometrically from the root to the tip."""
    return root * (tip / root) ** fraction


def _elimination_order(joints: list[list[int]], kinematic: list[bool]) -> Tensor:
    """Nodes [n, 3] (0 body or 1 joint, index, parent node), depth first from each joint on a kinematic body.
    Every child comes before its parent, so one forward and one backward pass solve the tree."""
    children: dict[int, list[int]] = {}
    for k, (parent, _) in enumerate(joints):
        children.setdefault(parent, []).append(k)
    nodes: list[tuple[int, int, int]] = []

    def visit_joint(k: int) -> int:
        body = visit_body(joints[k][1])
        nodes.append((1, k, -1))
        me = len(nodes) - 1
        nodes[body] = (0, nodes[body][1], me)
        return me

    def visit_body(e: int) -> int:
        below = [visit_joint(k) for k in children.get(e, [])]
        nodes.append((0, e, -1))
        me = len(nodes) - 1
        for c in below:
            nodes[c] = (1, nodes[c][1], me)
        return me

    for k, (parent, _) in enumerate(joints):
        if kinematic[parent]:
            visit_joint(k)
    return torch.tensor(nodes, dtype=torch.int32).reshape(-1, 3)
