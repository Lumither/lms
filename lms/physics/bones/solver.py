"""State and arrays of the guide particles, advanced one animation frame at a time by csrc/bones.cpp.

All arrays are CPU tensors, float64 or int32, whose memory the kernel reads and writes in place.
"""

from __future__ import annotations

import ctypes as ct
from collections.abc import Sequence
from typing import Any, NamedTuple

import torch
from torch import Tensor

from lms.motion.rig import Collider, RigData
from lms.motion.rotations import matrix_quaternions, qmul
from lms.motion.skinning import to_world
from lms.physics.contact.bone_rules import (
    HYBRID_BONES,
    HYBRID_REGIONS,
    GuideSegments,
    capsule_rules,
    guide_pairs,
    packed,
    surface_rules,
)
from lms.physics.contact.character_surface import CharacterSurface
from lms.physics.guides import Guides
from lms.physics.native import BoneConfig, BoneSystem, bone_library
from lms.physics.parameters import Params
from lms.physics.rods import rod_chain, rod_tree

REAL = torch.float64


class RigTargets(NamedTuple):
    """What the guides follow, world metres. Every field has the same leading batch dimensions, such as one per frame."""

    anchors: Tensor  # [..., particle, 3] where each particle would be if it followed its source bone rigidly
    frames: Tensor  # [..., source, 9] x axis, y axis and head of each source bone
    capsules: Tensor  # [..., collider, 7] axis ends and radius
    rods: Tensor  # [..., rod, 4] orientation of each rod segment if it followed its source bone rigidly
    bodies: Tensor  # [..., body, 7] centre and orientation of each rod body, likewise

    def at(self, k: int) -> RigTargets:
        """One instant of a batch; views, not copies."""
        return RigTargets(*(field[k] for field in self))


class BoneSolver:
    """Owns the arrays the native solver reads and writes. Topology is fixed after construction.

    Arrays carry their native names, so `solver.x` is the struct's x: [particle, 3] world metres.
    `rods` and `tree` hold the rod arrays; only the tree is solved when a part uses it.
    After construction every array may only be changed in place."""

    # What the native solver carries from one frame to the next; a checkpoint holds exactly these.
    STATE = ("x", "v", "cluster_q", "rod_q", "rod_omega", "body_x", "body_v", "body_q", "body_omega")
    # Projection kinds `trace` distinguishes, in native order.
    TRACED = ("distance", "tether", "shape", "outside", "body", "pair", "final", "stretch-shear", "bend-twist")

    def __init__(self, guides: Guides, colliders: Sequence[Collider], rig: RigData, settings: Params) -> None:
        g, p = guides, settings
        self.g, self.p, self.colliders, self.rig = g, p, list(colliders), rig
        self.scale = float(torch.linalg.det(rig.world[:3, :3]).abs() ** (1 / 3))
        self.rest = to_world(torch.stack(g.rest), rig.world)
        self.x, self.v = self.rest.clone(), torch.zeros_like(self.rest)
        self.w = torch.tensor(g.inv, dtype=REAL)
        self.free = self.w > 0  # dynamic particles, whichever model moves them
        self.mass = torch.where(self.free, 1 / self.w.clamp_min(1e-12), 1e4)
        self.drag = torch.tensor(g.drag, dtype=REAL)
        self.a0, self.a1 = self.x.clone(), self.x.clone()
        self.f0, self.f1 = (torch.zeros(len(g.sources), 9, dtype=REAL) for _ in range(2))

        self.edge = _index([(e.a, e.b) for e in g.edges], 2)
        self.edge_data = torch.stack((self._rest_distance(self.edge), torch.tensor([e.compliance for e in g.edges], dtype=REAL)), 1)
        self.tether = _index([(t.anchor, t.particle) for t in g.tethers], 2)
        self.tether_length = torch.tensor([t.length * self.scale for t in g.tethers], dtype=REAL)
        self.outside = _index([(o.outer, o.inner, o.source) for o in g.outside], 3)
        self.outside_gap = torch.tensor([o.gap for o in g.outside], dtype=REAL)
        self._build_clusters()

        self.segment = _index([(s.a, s.b) for s in g.segments], 2)
        self.segment_radius = torch.tensor([s.radius * self.scale for s in g.segments], dtype=REAL)
        self.segment_group = [s.group for s in g.segments]
        self.segments = GuideSegments(self.segment, self.segment_radius, self.segment_group, self.rest[self.segment.long()], g.names)
        capsules = self._capsules(torch.eye(4, dtype=REAL).expand(len(colliders), 4, 4))
        rules = capsule_rules(self.segments, capsules, self.colliders, rig.bodies, p)
        self.ignored, self.embedded, self.slack = rules.ignored, rules.embedded, rules.slack  # [segment, collider]
        self.pair = guide_pairs(self.segments, p)
        self.contact_compliance = self._contact_compliance()
        self.c0, self.c1 = capsules.clone(), capsules.clone()
        self.surface: CharacterSurface | None = None

        follows = sorted(g.evaluate.items())  # particles that only ride on the simulated curve
        self.rider = torch.tensor([i for i, _ in follows], dtype=torch.long)
        self.rides_on = torch.tensor([(c.a, c.b) for _, c in follows], dtype=torch.long).reshape(-1, 2)
        self.ride_at = torch.tensor([c.t for _, c in follows], dtype=REAL)[:, None]

        self.rods = rod_chain(g, self.rest, self.w, rig.world[:3, :3] / self.scale, p)
        self.tree = rod_tree(g, self.rods, self.segment, self.rest, self.w, p)
        # The bodies move these particles; particle projections leave them alone.
        self.w[torch.unique(self.tree.body_end).long()] = 0
        self.stats = torch.zeros(4, dtype=REAL)
        self.debug: Tensor | None = None
        self.lib = bone_library()
        self.cfg = BoneConfig(1 / p.frame_rate, (0.0, 0.0, -p.gravity), p.friction, p.margin, p.substeps, p.iterations)
        self.sys = BoneSystem()
        self._bind()

    def _rest_distance(self, pairs: Tensor) -> Tensor:
        a, b = pairs.long().unbind(1)
        return torch.linalg.vector_norm(self.rest[a] - self.rest[b], dim=1)

    def _build_clusters(self) -> None:
        clusters = self.g.clusters
        size = torch.tensor([len(c.members) for c in clusters], dtype=torch.long)
        self.cluster_start = torch.cat((torch.zeros(1, dtype=torch.long), size.cumsum(0))).int()
        self.cluster_index = torch.tensor([i for c in clusters for i in c.members], dtype=torch.int32)
        self.cluster_of = torch.repeat_interleave(torch.arange(len(clusters)), size)  # [member]
        rest = self.rest[self.cluster_index.long()]
        self.cluster_rest0 = rest - self.cluster_centres(rest)[self.cluster_of]  # authored offsets from the centre of mass
        self.cluster_rest = self.cluster_rest0.clone()
        self.cluster_rate = torch.tensor([c.rate for c in clusters], dtype=REAL)
        self.cluster_q = torch.tensor([1.0, 0, 0, 0], dtype=REAL).repeat(len(clusters), 1)

    def cluster_centres(self, members: Tensor) -> Tensor:
        """Centres of mass [cluster, 3] of member positions [member, 3]."""
        m = self.mass[self.cluster_index.long()]
        total = torch.zeros(len(self.g.clusters), dtype=REAL).index_add_(0, self.cluster_of, m)
        return torch.zeros(len(total), 3, dtype=REAL).index_add_(0, self.cluster_of, members * m[:, None]) / total[:, None]

    def _contact_compliance(self) -> Tensor:
        """Soft contact only near the hair tie, where a stiff pinned root has no room to move; elsewhere it stays hard."""
        path = torch.zeros(len(self.x), dtype=REAL)  # rest path length from the tie
        for t in self.g.tethers:
            path[t.particle] = max(float(path[t.particle]), t.length)
        near_root = path[self.segment[:, 0].long()] < self.p.hair_compliance_reach
        return torch.where(self.segments.of("hair") & near_root, self.p.hair_contact_compliance, torch.zeros((), dtype=REAL))

    def _bind(self) -> None:
        """Point the native struct at the arrays."""
        fields = (
            (self, ("x", "v", "w", "drag", "a0", "a1", "f0", "f1", "edge", "edge_data", "tether", "tether_length", "cluster_start",
                    "cluster_index", "cluster_rest", "cluster_rate", "cluster_q", "outside", "outside_gap", "segment", "segment_radius",
                    "slack", "pair", "c0", "c1", "stats", "contact_compliance")),
            (self.rods, ("rod", "rod_q", "rod_omega", "rod_data", "rod_k0", "rod_k1", "bend", "bend_data")),
            (self.tree, ("body_x", "body_v", "body_q", "body_omega", "body_data", "body_k0", "body_k1", "body_end", "joint",
                         "joint_data", "node", "segment_body", "volume", "volume_data")))
        for owner, names in fields:
            self.sys.point(**{name: getattr(owner, name) for name in names})
        self.sys.point(segment_mask=packed(self.ignored))
        s = self.sys
        s.n, s.nf, s.ne, s.nt = len(self.x), len(self.f0), len(self.edge), len(self.tether)
        s.nm, s.no, s.ns, s.np, s.nc = len(self.cluster_rate), len(self.outside), len(self.segment), len(self.pair), len(self.c0)
        # The Gauss-Seidel rods run only for hair.model = rod; the tree takes just their rest frames.
        s.nr, s.nb = (len(self.rods.rod), len(self.rods.bend)) if self.p.hair_model == "rod" else (0, 0)
        s.nbody, s.nj, s.nnode, s.nv = len(self.tree.body_x), len(self.tree.joint), len(self.tree.node), len(self.tree.volume)

    def attach_surface(self, surface: CharacterSurface) -> None:
        """Collide with the animated character surface: instead of the capsules (contact = mesh),
        or for torso, hips, neck and shoulders only (contact = hybrid)."""
        rules = surface_rules(self.segments, surface, self.rig, self.p)
        ignored = rules.ignored
        if self.p.contact == "mesh":
            self.ignored[:] = True
        elif self.p.contact == "hybrid":
            gives_way = [self.rig.jname(c.bone).startswith(HYBRID_BONES) for c in self.colliders]
            self.ignored |= torch.tensor(gives_way)
            ignored = ignored | ~torch.tensor([name in HYBRID_REGIONS for name in surface.regions])
        self.surface, self.surface_rest = surface, rules.rest
        self.mesh0, self.mesh1 = rules.rest.clone(), rules.rest.clone()
        self.sys.mesh = ct.cast(ct.pointer(surface.struct), ct.c_void_p)
        self.sys.nregion = len(surface.regions)
        self.sys.point(mesh0=self.mesh0, mesh1=self.mesh1, mesh_radius=rules.thickness, mesh_slack=rules.slack,
                       mesh_region=surface.region.int(), mesh_sided=rules.sided, mesh_mask=packed(ignored),
                       segment_mask=packed(self.ignored))

    # -----------------------------------------------------------------------
    # The rig as targets

    def targets(self, poses: Tensor, columns: dict[str, int]) -> RigTargets:
        """Targets for a batch of poses [..., bone, 4, 4]: armature-space motion from the bind pose, bones placed by `columns`."""
        world, g = self.rig.world, self.g
        source = world @ poses[..., [columns[b] for b in g.sources], :, :] @ torch.linalg.inv(world)  # world-space motion
        axes = source[..., :3, :2] / torch.linalg.vector_norm(source[..., :3, 0], dim=-1)[..., None, None]
        head = to_world(torch.stack([self.rig.bone_head(b) for b in g.sources]), world)
        frames = torch.cat((axes.mT.flatten(-2), _apply(source, head)), -1)
        follows = torch.tensor(g.source)
        anchors = _apply(source[..., follows, :, :], self.rest)
        turn = torch.stack((axes[..., 0], axes[..., 1], torch.linalg.cross(axes[..., 0], axes[..., 1])), -1)
        rods = qmul(matrix_quaternions(turn)[..., self.rods.rod_source, :], self.rods.rod_rest_q)
        ends = self.tree.body_end.long()
        centre = 0.5 * (anchors[..., ends[:, 0], :] + anchors[..., ends[:, 1], :])
        capsules = self._capsules(poses[..., [columns[c.bone] for c in self.colliders], :, :])
        return RigTargets(anchors, frames, capsules, rods, torch.cat((centre, rods[..., : len(ends), :]), -1))

    def bind_targets(self) -> RigTargets:
        bones = {*self.g.sources, *(c.bone for c in self.colliders)}
        return self.targets(torch.eye(4, dtype=REAL).expand(len(bones), 4, 4), {b: k for k, b in enumerate(sorted(bones))})

    def _capsules(self, poses: Tensor) -> Tensor:
        """[..., collider, 7] for each collider's bone pose [..., collider, 4, 4]."""
        rest, half_axis = (torch.zeros(len(self.colliders), *shape, dtype=REAL) for shape in ((4, 4), (3,)))
        for k, c in enumerate(self.colliders):
            rest[k], half_axis[k, c.axis] = c.rest, c.half
        placed = self.rig.world @ poses @ rest
        radius = torch.tensor([c.radius * self.scale for c in self.colliders], dtype=REAL)
        return torch.cat((_apply(placed, -half_axis), _apply(placed, half_axis), radius.expand(placed.shape[:-2])[..., None]), -1)

    def surface_at(self, frame: int | None, blend: float = 1.0) -> Tensor | None:
        """World positions of the character surface, None without one. frame None is the bind pose."""
        if self.surface is None:
            return None
        return self.surface_rest if frame is None else self.surface.pose(frame, blend).clone()

    # -----------------------------------------------------------------------
    # Advancing

    def place(self, targets: RigTargets) -> None:
        """Start at rest relative to the rig: particles on their anchors, rods on their rigid frames."""
        self.x[:], self.v[:] = targets.anchors, 0
        self.rods.rod_q[:], self.rods.rod_omega[:] = targets.rods, 0
        tree = self.tree
        tree.body_x[:], tree.body_q[:], tree.body_v[:], tree.body_omega[:] = targets.bodies[:, :3], targets.bodies[:, 3:], 0, 0

    def step(self, start: RigTargets, end: RigTargets, surface: tuple[Tensor, Tensor] | None = None) -> Tensor:
        """Advance one animation frame while the rig moves from start to end.

        surface holds the character surface at both instants, for contact = mesh or hybrid.
        Returns the native counters [4]. Raises FloatingPointError if the state stops being finite."""
        for at, targets in ((0, start), (1, end)):
            (self.a0, self.a1)[at][:], (self.f0, self.f1)[at][:] = targets.anchors, targets.frames
            (self.c0, self.c1)[at][:] = targets.capsules
            (self.rods.rod_k0, self.rods.rod_k1)[at][:] = targets.rods
            (self.tree.body_k0, self.tree.body_k1)[at][:] = targets.bodies
        if surface is not None:
            self.mesh0[:], self.mesh1[:] = surface
        self.stats.zero_()
        if self.debug is not None:
            self.debug.zero_()
        self.lib.xpbd_frame(ct.byref(self.cfg), ct.byref(self.sys))
        if len(self.rider):
            a, b = self.x[self.rides_on[:, 0]], self.x[self.rides_on[:, 1]]
            self.x[self.rider] = a + self.ride_at * (b - a)
        if not torch.isfinite(self.x).all():
            raise FloatingPointError("XPBD state became non-finite")
        return self.stats.clone()

    def segment_orientations(self) -> Tensor:
        """World quaternions [segment, 4] of the rods that are simulated."""
        return (self.tree.body_q if len(self.tree.body_q) else self.rods.rod_q).clone()

    # -----------------------------------------------------------------------
    # Continuation and tracing

    def state(self) -> dict[str, Tensor]:
        """A copy of everything `restore` needs to continue exactly."""
        return {name: self.sys.owners[name].clone() for name in self.STATE}

    def restore(self, state: dict[str, Tensor], exact: bool = True) -> list[str]:
        """Load a state(). Returns the arrays skipped for a different shape; with exact=True that is an error."""
        skipped = []
        for name in self.STATE:
            current = self.sys.owners[name]
            if name not in state or state[name].shape != current.shape:
                if exact:
                    raise ValueError(f"checkpoint {name}: shape {getattr(state.get(name), 'shape', None)} does not match {current.shape}")
                skipped.append(name)
                continue
            current[:] = state[name]
        return skipped

    def trace(self) -> None:
        """Record, per frame, the largest single correction of each kind in TRACED into `debug` [kind, 3]."""
        self.debug = torch.zeros(len(self.TRACED), 3, dtype=REAL)
        self.sys.point(debug=self.debug)


def _index(rows: Any, width: int) -> Tensor:
    return torch.tensor(rows, dtype=torch.int32).reshape(-1, width)


def _apply(transform: Tensor, points: Tensor) -> Tensor:
    """Transforms [..., n, 4, 4] applied to one point each [n, 3]."""
    return (transform[..., :3, :3] @ points[..., None])[..., 0] + transform[..., :3, 3]
