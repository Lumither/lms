"""Makes the authored shape the resting shape under gravity.

The PMX draws hair and cloth as they hang.
A solver whose stress-free state is that drawing would sag below it,
so the stress-free state is moved until the equilibrium in the bind pose lies on the drawing.
"""

from __future__ import annotations

import torch
from torch import Tensor

from lms.motion.rotations import qconj, qmul
from lms.physics.bones.solver import BoneSolver, RigTargets


def compensate(solver: BoneSolver, bind_pose: RigTargets, rounds: int) -> tuple[dict[str, Tensor], list[float]]:
    """Adjust cluster rest shapes and rod rest curvature in up to `rounds` + 1 settling passes without contact.

    Returns the adjusted arrays for `reuse`, and the largest distance from the drawing after each pass (m).
    Leaves the solver at rest in the bind pose."""
    errors = []
    rods, tree = solver.rods, solver.tree
    # Without contact the equilibrium is smooth; rest slack keeps contact neutral afterwards.
    colliders, pairs, solver.sys.nc, solver.sys.np = solver.sys.nc, solver.sys.np, 0, 0
    mesh, solver.sys.mesh = solver.sys.mesh, None
    # Shape clusters and rods converge separately. One part that stops improving must not freeze the other:
    # an unrelated cloth floor once stopped the hair's compensation early.
    in_clusters, in_rods = (torch.zeros(len(solver.x), dtype=torch.bool) for _ in range(2))
    in_clusters[solver.cluster_index.long()] = True
    in_rods[rods.rod.long()] = True
    in_clusters &= ~in_rods
    best_shape = best_rod = float("inf")
    keep_shape, keep_rod = solver.cluster_rest.clone(), (rods.bend_data[:, :3].clone(), tree.joint_data[:, :3].clone())
    shape_live, rod_live = bool(in_clusters.any()), bool(in_rods.any() and (len(tree.joint) or len(rods.bend)))
    for _ in range(rounds + 1):
        _return_to_rest(solver)
        # Zero velocity each frame: positions descend to the same static balance as the dynamic system, without swinging.
        for _ in range(solver.p.settle * 4):
            solver.step(bind_pose, bind_pose)
            solver.v[:] = 0
            rods.rod_omega[:] = 0
            tree.body_v[:], tree.body_omega[:] = 0, 0
        deviation = (solver.x - solver.rest).abs().amax(1)
        errors.append(float(deviation.max()))
        shape_error = float(deviation[in_clusters].max()) if in_clusters.any() else 0.0
        rod_error = float(deviation[in_rods].max()) if in_rods.any() else 0.0
        # Overlapping clusters can trade error; each part keeps the best rest state it found.
        if shape_live and shape_error >= best_shape:
            solver.cluster_rest[:] = keep_shape
            shape_live = False
        elif shape_live:
            best_shape, keep_shape = shape_error, solver.cluster_rest.clone()
        if rod_live and rod_error >= best_rod:
            rods.bend_data[:, :3], tree.joint_data[:, :3] = keep_rod
            rod_live = False
        elif rod_live:
            best_rod, keep_rod = rod_error, (rods.bend_data[:, :3].clone(), tree.joint_data[:, :3].clone())
        if not (shape_live or rod_live):
            break
        if len(tree.joint) and rod_live:
            _correct_joints(solver)
        if len(rods.bend) and rod_live:
            _correct_bends(solver)
        if shape_live:
            _correct_clusters(solver)
    solver.sys.nc, solver.sys.np = colliders, pairs
    solver.sys.mesh = mesh
    _return_to_rest(solver)
    solver.cluster_q[:] = solver.cluster_q.new_tensor([1.0, 0, 0, 0])
    return dict(cluster_rest=solver.cluster_rest.clone(), bend_rest=rods.bend_data[:, :3].clone(),
                joint_rest=tree.joint_data[:, :3].clone()), errors


def reuse(solver: BoneSolver, bind_pose: RigTargets, result: dict[str, Tensor]) -> None:
    """Load an earlier result for the same settings. Leaves exactly the state `compensate` would."""
    solver.cluster_rest[:] = result["cluster_rest"]
    solver.rods.bend_data[:, :3] = result["bend_rest"]
    solver.tree.joint_data[:, :3] = result["joint_rest"]
    solver.tree.body_k0[:] = bind_pose.bodies
    _return_to_rest(solver)
    solver.cluster_q[:] = solver.cluster_q.new_tensor([1.0, 0, 0, 0])


def _return_to_rest(solver: BoneSolver) -> None:
    rods, tree = solver.rods, solver.tree
    solver.x[:], solver.v[:] = solver.rest, 0
    rods.rod_q[:], rods.rod_omega[:] = rods.rod_rest_q, 0
    tree.body_x[:], tree.body_q[:], tree.body_v[:], tree.body_omega[:] = tree.body_k0[:, :3], tree.body_rest_q, 0, 0


def _correct_joints(solver: BoneSolver) -> None:
    """Shift each joint's rest Darboux vector by the gap between authored and settled curvature."""
    tree = solver.tree
    parent, child = tree.joint.long().unbind(1)
    r = qmul(qconj(tree.body_q[parent]), tree.body_q[child])
    r = torch.where(r[:, :1] < 0, -r, r)
    lbar = tree.body_data[parent, 1] + tree.body_data[child, 1]
    settled = 2 * r[:, 1:] / lbar[:, None]
    tree.joint_data[:, :3] += solver.p.rod_compensate_relax * (tree.joint_rest0 - settled)


def _correct_bends(solver: BoneSolver) -> None:
    rods = solver.rods
    e, f = rods.bend.long().unbind(1)
    settled = qmul(qconj(rods.rod_q[e]), rods.rod_q[f])[:, 1:]
    current = rods.bend_data[:, :3]
    nearer = ((settled - current) ** 2).sum(1) <= ((settled + current) ** 2).sum(1)
    rods.bend_data[:, :3] += solver.p.compensate_relax * (rods.bend_rest0 - torch.where(nearer[:, None], settled, -settled))


def _correct_clusters(solver: BoneSolver) -> None:
    """Move each cluster's rest shape by its settled deformation, in the cluster's own rotated frame."""
    of, authored = solver.cluster_of, solver.cluster_rest0
    members = solver.cluster_index.long()
    settled = solver.x[members]
    offset = settled - solver.cluster_centres(settled)[of]
    moments = (offset * solver.mass[members][:, None])[:, :, None] * authored[:, None, :]
    A = torch.zeros(len(solver.g.clusters), 3, 3, dtype=authored.dtype).index_add_(0, of, moments)
    U, _, Vt = torch.linalg.svd(A)
    sign = torch.ones(len(A), 3, dtype=A.dtype)
    sign[:, 2] = torch.sign(torch.linalg.det(U @ Vt))  # a rotation, not a reflection
    R = (U * sign[:, None]) @ Vt
    in_rest_frame = (offset[:, None] @ R[of])[:, 0]
    solver.cluster_rest += solver.p.compensate_relax * (authored - in_rest_frame)
