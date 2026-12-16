"""Crossing definitions on shapes whose answer is known by construction (no recordings needed)."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from lms import Frames, Run
from lms.geometry import mesh_edges
from lms.interop import npz
from lms.metrics import TOUCH, edge_hits, layer_crossings, thigh_crossings
from lms.physics.composition import SCHEMA
from lms.physics.presets import mesh_cloth


def sheet(height: float, size: float = 1.0, n: int = 4) -> tuple[Tensor, Tensor]:
    """A square grid of triangles at z = height."""
    g = torch.linspace(-size / 2, size / 2, n + 1, dtype=torch.float64)
    y, x = torch.meshgrid(g, g, indexing="ij")
    points = torch.stack((x, y, torch.full_like(x, height)), -1).reshape(-1, 3)
    quads = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i, (j + 1) * (n + 1) + i + 1) for j in range(n) for i in range(n)]
    return points, torch.tensor([t for a, b, c, d in quads for t in ((a, b, d), (a, d, c))], dtype=torch.int32)


def tube(radius: float = 0.1, half: float = 1.0, n: int = 12) -> tuple[Tensor, Tensor]:
    """An open tube along x, standing in for a limb."""
    angle = torch.arange(n, dtype=torch.float64) * 2 * math.pi / n
    ring = torch.stack((torch.zeros(n, dtype=torch.float64), radius * angle.cos(), radius * angle.sin()), 1)
    shift = torch.tensor([half, 0, 0], dtype=torch.float64)
    k = torch.arange(n)
    m = (k + 1) % n
    return torch.cat((ring - shift, ring + shift)), torch.cat((torch.stack((k, m, m + n), 1), torch.stack((k, m + n, k + n), 1))).int()


SEGMENT = torch.tensor([[0, 1]], dtype=torch.int32)


class EdgeHits(unittest.TestCase):
    def counts(self, points: Any, edges: Tensor, target: tuple[Tensor, Tensor]) -> tuple[int, int]:
        hits = edge_hits(torch.as_tensor(points, dtype=torch.float64), edges, *target)
        return len(hits.crossing), len(hits.touching)

    def test_separated(self) -> None:
        a, b = sheet(0), sheet(0.001)
        self.assertEqual(self.counts(a[0], mesh_edges(a[1]), b), (0, 0))

    def test_crossing_with_both_ends_outside_the_limb(self) -> None:
        limb = tube()
        ends = torch.tensor([[0.03, 0.01, -0.5], [0.03, 0.01, 0.5]])
        self.assertTrue((ends[:, 1:].norm(dim=1) > 0.1).all())
        self.assertEqual(self.counts(ends, SEGMENT, limb), (1, 0))  # two triangles pierced, one edge

    def test_end_inside(self) -> None:
        self.assertEqual(self.counts([[0.03, 0.01, 0], [0.03, 0.01, 0.5]], SEGMENT, tube()), (1, 0))

    def test_tangent_is_touching(self) -> None:
        plane = sheet(0)
        self.assertEqual(self.counts([[-0.1, 0.03, 0], [0.1, 0.03, 0]], SEGMENT, plane), (0, 1))  # in the plane
        self.assertEqual(self.counts([[0.03, 0.01, 0], [0.03, 0.01, 1]], SEGMENT, plane), (0, 1))  # an end on it
        gap = 10 * TOUCH
        self.assertEqual(self.counts([[0.03, 0.01, gap], [0.03, 0.01, 1]], SEGMENT, plane), (0, 0))
        self.assertEqual(self.counts([[0.03, 0.01, -gap], [0.03, 0.01, 1]], SEGMENT, plane), (1, 0))

    def test_through_a_shared_border_counts_once(self) -> None:
        self.assertEqual(self.counts([[0, 0, -1], [0, 0, 1]], SEGMENT, sheet(0)), (1, 0))  # a grid vertex
        self.assertEqual(self.counts([[0.1, 0, -1], [0.1, 0, 1]], SEGMENT, sheet(0)), (1, 0))  # an inner edge

    def test_missing_the_triangle_but_not_its_plane(self) -> None:
        self.assertEqual(self.counts([[2, 0, -1], [2, 0, 1]], SEGMENT, sheet(0)), (0, 0))

    def test_agrees_with_tetrahedron_volumes(self) -> None:
        """Another route to the same definition: which side of each plane the corners lie on."""
        torch.manual_seed(0)
        points, target = torch.randn(400, 3, dtype=torch.float64), torch.randn(300, 3, dtype=torch.float64)
        edges, tri = torch.arange(400, dtype=torch.int32).reshape(-1, 2), torch.arange(300, dtype=torch.int32).reshape(-1, 3)
        p, q = (points[edges[:, k].long()][:, None].expand(-1, len(tri), 3) for k in (0, 1))
        a, b, c = (target[tri[:, k].long()].expand(len(edges), -1, 3) for k in range(3))

        def side(o: Tensor, u: Tensor, v: Tensor, w: Tensor) -> Tensor:
            return torch.linalg.det(torch.stack((u - o, v - o, w - o), -2)).sign()

        around = side(p, q, a, b), side(p, q, b, c), side(p, q, c, a)
        pierced = (side(p, a, b, c) != side(q, a, b, c)) & (around[0] == around[1]) & (around[1] == around[2])
        expected = torch.nonzero(pierced.any(1))[:, 0]
        self.assertGreater(len(expected), 20)
        torch.testing.assert_close(edge_hits(points, edges, target, tri).crossing, expected)


def fake_run(folder: Path, parts: dict[str, tuple[Tensor, Tensor]] | None) -> Run:
    """A two-frame run whose rendered garment is exactly the given meshes; in the second frame the first part is far away."""
    arrays: dict[str, Any] = dict(frames=[10, 11], params=json.dumps(SCHEMA.to_record(mesh_cloth())))
    if parts is not None:
        counts = [len(points) for points, _ in parts.values()]
        x = torch.cat([points for points, _ in parts.values()])
        tri = torch.cat([t + sum(counts[:k]) for k, (_, t) in enumerate(parts.values())])
        moved = x.clone()
        moved[: counts[0], 2] += 8
        carrier = torch.stack([torch.nonzero((tri == v).any(1))[0, 0] for v in range(len(x))])
        arrays |= dict(
            garment_x=torch.stack((x, moved)).half(), garment_origin=torch.zeros(2, 3), garment_tri=tri, garment_embed_tri=carrier.int(),
            garment_embed_bary=(tri[carrier] == torch.arange(len(x))[:, None]).float(), garment_embed_offset=torch.zeros(len(x)),
            garment_render_tri=tri, garment_materials=list(parts),
            garment_render_material=torch.cat([torch.full((len(t),), k) for k, (_, t) in enumerate(parts.values())]).int())
    path = folder / "0123456789abcdef.npz"
    npz.write(path, arrays)
    return Run.open(path)


class Reports(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def test_intersecting_layers(self) -> None:
        points, tri = sheet(0)
        tilted = points @ torch.tensor([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]], dtype=torch.float64), tri
        run = fake_run(Path(self.folder.name), {"q01": tilted, "q02": sheet(0.03), "q201": sheet(-5)})
        report = layer_crossings(run, frames=Frames(10, 11))
        outer_lining = report.pairs["outer skirt / inner lining"]
        self.assertGreater(outer_lining.a_edges[0], 0)
        self.assertEqual((outer_lining.a_edges[1], outer_lining.b_edges[1], outer_lining.frames_with_hit), (0, 0, 1))
        self.assertEqual(report.pairs["outer skirt / overlay"].frames_with_hit, 0)
        self.assertIsNone(outer_lining.depth)

    def test_missing_data_is_unavailable(self) -> None:
        run = fake_run(Path(self.folder.name), None)
        for report in (layer_crossings(run, frames=Frames(10, 11)), thigh_crossings(run, frames=Frames(10, 11)),
                       layer_crossings(run, frames=Frames(9, 11))):
            self.assertTrue(report.unavailable)
            self.assertEqual(report.pairs, {})
            self.assertIn("unavailable", str(report))

    def test_thighs_need_the_surface_the_run_used(self) -> None:
        run = fake_run(Path(self.folder.name), {"q01": sheet(0), "q02": sheet(1), "q201": sheet(2)})
        self.assertIn("surface", thigh_crossings(run, frames=Frames(10, 11)).unavailable or "")

    def test_identity_follows_interval_and_stride(self) -> None:
        run = fake_run(Path(self.folder.name), {"q01": sheet(0), "q02": sheet(1), "q201": sheet(2)})
        keys = {layer_crossings(run, frames=f, stride=s).key for f, s in ((Frames(10, 11), 1), (Frames(10, 11), 2), (Frames(10, 10), 1))}
        self.assertEqual(len(keys), 3)


if __name__ == "__main__":
    unittest.main()
