"""The tree rod's material units against beam theory, through the real solver."""

from __future__ import annotations

import unittest

import torch
from torch import Tensor

from lms.motion.rig import RigData
from lms.motion.rotations import qconj, qmul, quaternion_matrices, skew
from lms.physics import Physics, Solver
from lms.physics.bones.solver import BoneSolver
from lms.physics.guides import Edge, Guides, Rod
from lms.physics.hair import TreeHair
from lms.physics.parameters import flatten

DENSITY = 0.09  # kg/m


def cantilever(segments: int, stiffness: float, iterations: int = 10) -> float:
    """Tip sag (m) of a 1 m rod clamped horizontally at one end, after 30 s of damped settling.

    stiffness is EI in N m^2."""
    p = flatten(Physics(garment=None, tie=None, solver=Solver(iterations=iterations, compensation=0),
                        hair=TreeHair(bend=stiffness, bend_tip=stiffness, density=DENSITY, drag=3.0, angular_drag=3.0)))
    g, h = Guides(), 1.0 / segments

    def at(x: float) -> Tensor:
        return torch.tensor([x, 0, 1], dtype=torch.float64)

    ids = [g.add("k0", at(-h), 0.0, 0, 0, "hairX"), g.add("k1", at(0), 0.0, 0, 0, "hairX")]
    ids += [g.add(f"p{k}", at(k * h), 1 / (DENSITY * h), 3.0, 0, "hairX") for k in range(1, segments + 1)]
    for a, b in zip(ids, ids[1:]):
        g.edges.append(Edge(a, b, 1e-7, "hair"))
        g.rods.append(Rod(a, b, 0.0, "hair"))
    g.bends.extend((e, e + 1) for e in range(len(g.rods) - 1))
    g.rod_lateral[0] = torch.tensor([0, 1.0, 0], dtype=torch.float64)
    g.follow("root")
    eye = torch.eye(4, dtype=torch.float64)
    rig = RigData(["root"], ["root"], [-1], [[]], torch.zeros(1, 3, dtype=torch.float64), eye[None, 2, :3], eye[None], eye, [], {}, [])
    solver = BoneSolver(g, [], rig, p)
    clamped = solver.bind_targets()
    solver.place(clamped)
    for _ in range(900):
        solver.step(clamped, clamped)
    return float(1 - solver.x[ids[-1], 2])


class TreeRod(unittest.TestCase):
    def test_cantilever_converges_to_beam_theory(self) -> None:
        """Sag under its own weight is w L^4 / (8 EI). Wrong units in either compliance miss this badly:
        treating the joint gap as a strain makes 2.5 cm joints 1600 times too soft."""
        exact = DENSITY * 9.81 / (8 * 10.0)
        errors = [cantilever(n, 10.0) / exact - 1 for n in (10, 20, 40)]
        print(f"\ncantilever: exact {1000 * exact:.2f} mm, relative error at 10, 20, 40 segments {[round(e, 3) for e in errors]}")
        self.assertTrue(0 < errors[2] < 0.06)
        for coarse, fine in zip(errors, errors[1:]):
            self.assertAlmostEqual(coarse / fine, 2, delta=0.35)  # first order in segment length

    def test_direct_solve_does_not_depend_on_iterations(self) -> None:
        self.assertAlmostEqual(cantilever(20, 10.0, iterations=1), cantilever(20, 10.0, iterations=10), delta=1e-4)

    def test_darboux_jacobian_convention(self) -> None:
        """The derivative written in csrc/bones.cpp joint_eval: world rotation vectors, measured in the parent's frame."""
        torch.manual_seed(2)
        parent, child = (q / q.norm() for q in torch.randn(2, 4, dtype=torch.float64))

        def darboux(turn: Tensor) -> Tensor:
            """Twice the vector part of the relative rotation after small world rotations [parent and child, 3]."""
            moved = [qmul(torch.cat((torch.ones(1, dtype=turn.dtype), t / 2)), q) for t, q in zip(turn, (parent, child))]
            return 2 * qmul(qconj(moved[0]), moved[1])[1:]

        derivative = torch.func.jacrev(darboux)(torch.zeros(2, 3, dtype=torch.float64))  # [3, body, 3]
        relative = qmul(qconj(parent), child)
        written = (relative[0] * torch.eye(3, dtype=torch.float64) - skew(relative[1:])) @ quaternion_matrices(parent).T
        torch.testing.assert_close(derivative[:, 1], written)
        torch.testing.assert_close(derivative[:, 0], -written)


if __name__ == "__main__":
    unittest.main()
