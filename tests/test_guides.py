"""Settings reach the arrays the native solver reads."""

from __future__ import annotations

import unittest

import torch

from lms.motion.rig import load_rig_motion
from lms.motion.surface_recording import SurfaceRecording
from lms.physics import files
from lms.physics.bones.simulation import new_solver
from lms.physics.bones.solver import BoneSolver
from lms.physics.contact.capsules import fit_proxies
from lms.physics.parameters import flatten
from tests.recordings import RIG_RECORDING, SURFACE_RECORDING, have_recordings


@have_recordings
class Propagation(unittest.TestCase):
    """Settings reach the arrays the native solver reads."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.inp = load_rig_motion(RIG_RECORDING)

    def solver(self, *overrides: str, preset: str = "m07-fitted") -> BoneSolver:
        p = flatten(files.resolve(preset, overrides=[*overrides, "contact=pmx"]).physics)
        return new_solver(self.inp.rig, p)

    def edges(self, s: BoneSolver, group: str, kind: str) -> torch.Tensor:
        k = [i for i, (_, j, _, kk) in enumerate(s.g.edges) if s.g.group[j] == group and kk == kind]
        return s.edge_data[k, 1]

    def test_cloth_layers_are_independent(self) -> None:
        s = self.solver("skirt_ring=1e-3", "panel_shear=2e-3", "panel_column=5e-7", "skirt_radius=0.02", "panel_gap=0.01")
        self.assertTrue(torch.all(self.edges(s, "skirt", "ring") == 1e-3))
        self.assertTrue(torch.all(self.edges(s, "panel", "ring") == 3e-4))
        self.assertTrue(torch.all(self.edges(s, "panel", "shear") == 2e-3))
        self.assertTrue(torch.all(self.edges(s, "skirt", "shear") == 3e-4))
        self.assertTrue(torch.all(self.edges(s, "panel", "column") == 5e-7))
        radius = {g: s.segment_radius[[k for k, gg in enumerate(s.segment_group) if gg == g]] for g in ("skirt", "panel")}
        for layer, metres in (("skirt", 0.02), ("panel", 0.012)):
            self.assertTrue(torch.allclose(radius[layer], torch.tensor(metres * s.scale, dtype=torch.float64)))
        self.assertTrue(torch.all(s.outside_gap == 0.01))

    def test_tie_parameters_reach_the_rod(self) -> None:
        s = self.solver("tie_radius=0.01", "tie_angular_drag=7", "tie_twist=0.5", "rod_twist=0.9")
        tie = [k for k, g in enumerate(s.segment_group) if g == "tie"]
        self.assertTrue(torch.allclose(s.segment_radius[tie], torch.tensor(0.01 * s.scale, dtype=torch.float64)))
        tie_rod = torch.tensor([r.material == "tie" for r in s.g.rods])
        self.assertTrue(torch.all(s.tree.body_data[tie_rod, 6] == 7) and torch.all(s.tree.body_data[~tie_rod, 6] == 2))

    def test_end_markers_switch(self) -> None:
        on, off = self.solver(), self.solver("skirt_end_markers=false")
        self.assertEqual(sum(1 for n in on.g.names if n.startswith("skirt7")), 18)
        self.assertEqual(sum(1 for n in off.g.names if n.startswith("skirt7")), 0)
        self.assertEqual(sum(1 for b in off.g.bones if b.group == "skirt"), 18 * 6)

    @have_recordings
    def test_fit_percentile_regenerates_proxies(self) -> None:
        d = SurfaceRecording.load(SURFACE_RECORDING)
        a = fit_proxies(d, self.inp.rig, self.inp.rig.colliders, 50.0, True)
        b = fit_proxies(d, self.inp.rig, self.inp.rig.colliders, 90.0, True)
        self.assertTrue(all(y.radius >= x.radius for x, y in zip(a, b)) and any(y.radius > x.radius for x, y in zip(a, b)))
