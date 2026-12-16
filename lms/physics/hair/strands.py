"""Builds the guides of the twin tails from the PMX hair bones.

A tail is a tree: the HZ trunk is pinned at the hair tie and carries the strands HA, HB and HC.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from lms.motion.bone_channels import DrivenBone
from lms.motion.rig import RigData
from lms.physics.guides import Cluster, CurvePoint, Edge, Guides, Rod, Segment, Tether, arc_length
from lms.physics.parameters import Params


@dataclass(frozen=True)
class Node:
    """A joint of the tail: a bone's head, or the tail of a bone without children."""

    name: str
    position: Tensor  # [3] armature space
    parent: int  # index of the parent node, -1 at the root
    strand: str  # Z for the trunk, else A, B or C
    radius: float
    fixed: bool  # follows the head rigidly
    mass: float  # of the PMX rigid body


def twin_tail(g: Guides, rig: RigData, side: str, frame: int, p: Params) -> None:
    """Add one side's tail ("右" or "左") to the guides. `frame` is the index of the head in g.sources."""
    authored, bones = authored_tree(rig, side, p)
    nodes, on_curve = resampled_tree(authored, p.hair_resolution)

    index: list[int] = []  # particle of each simulated node
    particle: dict[str, int] = {}
    parent_of: dict[int, int] = {}  # particle -> particle
    pmx_mass: dict[int, float] = {}
    leaves: list[int] = []
    has_child = {n.parent for n in nodes}
    for k, n in enumerate(nodes):
        group = f"hair{side}{n.strand}"
        i = g.add(n.name, n.position, 0.0 if n.fixed else 1 / p.hair_mass, p.hair_drag, frame, group)
        index.append(i)
        particle[n.name] = i
        pmx_mass[i] = n.mass
        if n.parent >= 0:
            a = parent_of[i] = index[n.parent]
            g.edges.append(Edge(a, i, p.stretch, "hair"))
            g.segments.append(Segment(a, i, n.radius * p.hair_radius_scale, group))
            if k not in has_child:
                leaves.append(i)
    for k, (a, b, t) in on_curve.items():
        i = g.add(authored[k].name, authored[k].position, 0.0, p.hair_drag, frame, f"hair{side}{authored[k].strand}")
        particle[authored[k].name] = i
        g.evaluate[i] = CurvePoint(index[a], index[b], t)
    for bone, head, tail in bones:
        g.bones.append(DrivenBone(bone, particle[authored[head].name], particle[authored[tail].name], None, "hair"))

    def path(i: int) -> list[int]:
        """Particles from the root to i."""
        out = [i]
        while out[-1] in parent_of:
            out.append(parent_of[out[-1]])
        return out[::-1]

    root = particle[rig.J[f"{side}HZ1"]]
    chains = [path(leaf) for leaf in leaves]
    longest = max(sum(g.distance(a, b) for a, b in zip(c, c[1:])) for c in chains)
    seen: set[tuple[int, ...]] = set()
    for chain in chains:
        along = arc_length([g.rest[i] for i in chain])
        g.tethers += [Tether(root, i, along[k]) for k, i in enumerate(chain[1:], 1)]
        if p.hair_model == "shape":
            _shape_windows(g, chain, [s / longest for s in along], seen, p)
    g.tethers[:] = list(dict.fromkeys(g.tethers))
    if p.hair_model in ("rod", "tree"):
        _rod_segments(g, rig.bone_matrix(rig.J[f"{side}HZ1"])[:3, 0], parent_of, path, longest)
        for i in pmx_mass:
            if g.inv[i] > 0:
                near = [g.distance(i, parent_of[i])] + [g.distance(i, c) for c, q in parent_of.items() if q == i]
                g.inv[i] = 1 / (p.rod_density * 0.5 * sum(near))
    if p.hair_bend >= 0:
        for i, j in parent_of.items():
            if j in parent_of:
                g.edges.append(Edge(parent_of[j], i, p.hair_bend, "bend"))
    if p.hair_mass_profile == "pmx" and p.hair_model == "shape":
        # PMX ratios, rescaled so the side keeps its total dynamic mass.
        free = [i for i in pmx_mass if g.inv[i] > 0]
        scale = len(free) * p.hair_mass / sum(pmx_mass[i] for i in free)
        for i in free:
            g.inv[i] = 1 / (pmx_mass[i] * scale)
    _strand_spacing(g, side, p)


def authored_tree(rig: RigData, side: str, p: Params) -> tuple[list[Node], list[tuple[str, int, int]]]:
    """The PMX tail: a node per bone head plus one per leaf tail, parents first.
    Also each bone with the nodes it spans."""
    trunk_tip = rig.J.get(f"{side}HZ先")
    nodes: list[Node] = []
    bones: list[tuple[str, int, int]] = []

    def walk(bone: str, parent: int, depth: int, strand: str) -> int:
        i = len(nodes)
        # HZ1 and HZ2 hold the hair tie; both follow the head.
        nodes.append(Node(bone, rig.bone_head(bone), parent, strand, rig.radius.get(bone, 0.02), depth < 2,
                          rig.bodies.get(bone, {}).get("mass", 1.0)))
        children = [c for c in rig.children[rig.index[bone]] if rig.jname(c).startswith(side + "H")]
        if not children:
            tail = rig.bone_tail(bone)
            if p.hair_tail == "straight" and parent >= 0:
                # PMX end bones point anywhere; continue the chain instead.
                d = nodes[i].position - nodes[parent].position
                tail = nodes[i].position + d / torch.linalg.vector_norm(d) * torch.linalg.vector_norm(tail - nodes[i].position)
            nodes.append(replace(nodes[i], name=bone + ".tail", position=tail, parent=i, fixed=False))
            bones.append((bone, i, i + 1))
            return i
        follow = next((c for c in children if c == trunk_tip), children[0])
        slot = len(bones)
        bones.append((bone, i, i))
        heads = {c: walk(c, i, depth + 1, strand if c == follow else rig.jname(c)[len(side) + 1]) for c in children}
        bones[slot] = (bone, i, heads[follow])
        return i

    walk(rig.J[f"{side}HZ1"], -1, 0, "Z")
    return nodes, bones


def resampled_tree(nodes: list[Node], resolution: float) -> tuple[list[Node], dict[int, CurvePoint]]:
    """Resample every run between key nodes (the tie, junctions and leaves) uniformly in arc length.

    resolution is segments per authored segment; 0 keeps the authored nodes.
    Returns the simulated nodes, and where each dropped authored node lies between two of them."""
    children: dict[int, list[int]] = {}
    for k, n in enumerate(nodes):
        if n.parent >= 0:
            children.setdefault(n.parent, []).append(k)
    out: list[Node] = []
    on_curve: dict[int, CurvePoint] = {}
    kept: dict[int, int] = {}  # authored node -> simulated node

    def is_key(k: int) -> bool:
        return resolution <= 0 or nodes[k].fixed or nodes[k].parent < 0 or len(children.get(k, [])) != 1 \
            or nodes[nodes[k].parent].fixed

    def emit(node: Node) -> int:
        out.append(node)
        return len(out) - 1

    def runs_from(k: int) -> None:
        for c in children.get(k, []):
            run = [k, c]
            while not is_key(run[-1]):
                run.append(children[run[-1]][0])
            pts = [nodes[r].position for r in run]
            s = arc_length(pts)
            count = max(1, int(round((len(run) - 1) * resolution))) if resolution > 0 else len(run) - 1
            if nodes[run[-1]].fixed:
                count = len(run) - 1  # the hair tie stays rigid at every resolution
            u = [s[-1] * m / count for m in range(count + 1)] if resolution > 0 else s
            ids = [kept[k]]
            for m in range(1, count + 1):
                j = min(bisect_right(s, u[m]) - 1, len(run) - 2)
                f = (u[m] - s[j]) / max(s[j + 1] - s[j], 1e-12)
                like = nodes[run[j + 1]] if m < count else nodes[run[-1]]
                position = pts[j] + f * (pts[j + 1] - pts[j]) if m < count else pts[-1]
                name = like.name if (m == count or resolution <= 0) else f"{nodes[run[0]].name}~{m}"
                ids.append(emit(replace(like, name=name, position=position, parent=ids[-1], fixed=like.fixed and m == count)))
            kept[run[-1]] = ids[-1]
            for i, r in enumerate(run[1:-1], 1):
                j = min(bisect_right(u, s[i]) - 1, count - 1)
                on_curve[r] = CurvePoint(ids[j], ids[j + 1], (s[i] - u[j]) / max(u[j + 1] - u[j], 1e-12))
            runs_from(run[-1])

    kept[0] = emit(nodes[0])
    runs_from(0)
    return out, on_curve


def _shape_windows(g: Guides, chain: list[int], depth: list[float], seen: set[tuple[int, ...]], p: Params) -> None:
    """Shape matching in overlapping windows of three sizes along one root-to-leaf chain.
    Short windows hold local curls; long ones carry the hairstyle to the tip within a few iterations."""
    w = p.hair_window
    for size, stride, scale in ((w, 1, 1.0), (2 * w - 1, w - 1, 0.35), (4 * w - 3, 2 * w - 2, 0.12))[: p.hair_levels]:
        for k in range(0, max(1, len(chain) - size + stride), stride):
            window = tuple(chain[k : k + size])
            if len(window) < 3 or window in seen:
                continue
            seen.add(window)
            middle = depth[min(k + size // 2, len(chain) - 1)]
            rate = p.hair_shape_root * (p.hair_shape_tip / p.hair_shape_root) ** (middle**p.hair_profile)
            g.clusters.append(Cluster(list(window), scale * rate))


def _rod_segments(g: Guides, lateral: Tensor, parent_of: dict[int, int],
                  path: Callable[[int], list[int]], longest: float) -> None:
    """One rod per hair edge, and a joint from each to every child, so branches stay continuous at junctions."""
    rod_of: dict[int, int] = {}
    order = sorted(parent_of, key=lambda i: len(path(i)))
    for i in order:
        a = parent_of[i]
        along = sum(g.distance(x, y) for x, y in zip(path(a), path(a)[1:])) + 0.5 * g.distance(a, i)
        rod_of[i] = len(g.rods)
        g.rods.append(Rod(a, i, along / longest, "hair"))
    for i in order:
        a = parent_of[i]
        if a in rod_of:
            g.bends.append((rod_of[a], rod_of[i]))
        else:
            g.rod_lateral[rod_of[i]] = lateral


def _strand_spacing(g: Guides, side: str, p: Params) -> None:
    """Soft distances that keep the three strands of a side spaced like the authored hairstyle."""
    strands: dict[str, list[int]] = {}
    for i, group in enumerate(g.group):
        if group.startswith(f"hair{side}") and group[-1] in "ABC" and i not in g.evaluate:
            strands.setdefault(group[-1], []).append(i)
    keys = sorted(strands)
    for a, b in zip(keys, keys[1:] + keys[:1]):
        for k in range(0, min(len(strands[a]), len(strands[b])), p.hair_volume_stride):
            if p.hair_volume >= 0:
                g.edges.append(Edge(strands[a][k], strands[b][k], p.hair_volume, "volume"))
