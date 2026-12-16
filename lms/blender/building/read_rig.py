"""Reads the rig of an imported PMX for the simulation: bones, colliders and recorded motion."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import bpy
import numpy as np
import numpy.typing as npt

from lms.interop.rig_snapshot import RigSnapshot
from lms.motion.character import PANEL_MATERIALS

Array = npt.NDArray[np.float64]


class RigidBodies(NamedTuple):
    """What the simulation needs from the PMX rigid bodies, in the bind pose."""

    colliders: list[dict[str, Any]]  # static capsules and spheres, as RigSnapshot.colliders
    radius: dict[str, float]  # authored radius by bone
    by_bone: dict[str, dict[str, Any]]  # mass, collision group and mask, damping


def read_rigid_bodies(scene: bpy.types.Scene, arm: bpy.types.Object) -> RigidBodies:
    """Read them before remove_rigid deletes the objects and before the motion is applied."""
    inv = arm.matrix_world.inverted()
    colliders, radius, by_bone = [], {}, {}
    for r in scene.objects:
        if r.mmd_type != "RIGID_BODY":
            continue
        relation = r.constraints.get("mmd_tools_rigid_parent")
        bone = relation.subtarget if relation else r.mmd_rigid.bone
        if not bone:
            continue
        radius.setdefault(bone, r.mmd_rigid.size[0])
        name = arm.pose.bones[bone].mmd_bone.name_j
        group, mask = pmx_group(r)
        if bone not in by_bone:
            rb = r.rigid_body
            by_bone[bone] = dict(mass=rb.mass if rb else 0.0, group=group, mask=mask, type=int(r.mmd_rigid.type),
                                 linear_damping=rb.linear_damping if rb else 0.0, angular_damping=rb.angular_damping if rb else 0.0)
        if r.mmd_rigid.type != "0" or r.mmd_rigid.shape not in ("SPHERE", "CAPSULE") or "HZ" in name:
            continue
        ext = np.abs(np.array(r.bound_box[6]) - np.array(r.bound_box[0]))
        capsule = r.mmd_rigid.shape == "CAPSULE"
        colliders.append(dict(name=r.name, bone=bone, rest=np.array(inv @ r.matrix_world).tolist(), radius=r.mmd_rigid.size[0],
                              half=r.mmd_rigid.size[1] / 2 if capsule else 0.0, axis=int(np.argmax(ext)), group=group, mask=mask))
    return RigidBodies(colliders, radius, by_bone)


def pmx_group(r: bpy.types.Object) -> tuple[int, int]:
    """PMX collision group and non-collision mask (bit per group) of a rigid body object."""
    return int(r.mmd_rigid.collision_group_number), sum(1 << i for i, v in enumerate(r.mmd_rigid.collision_group_mask) if v)


def remove_rigid(scene: bpy.types.Scene, drop: Callable[[str], bool]) -> int:
    """Delete rigid bodies selected by drop(name_j) and every joint that touches them."""
    gone = {r for r in scene.objects if r.mmd_type == "RIGID_BODY" and drop(r.name.split("_", 1)[-1])}
    for j in [o for o in scene.objects if o.mmd_type == "JOINT"]:
        c = j.rigid_body_constraint
        if c is None or c.object1 in gone or c.object2 in gone:
            bpy.data.objects.remove(j)
    for r in gone:
        bpy.data.objects.remove(r)
    return len(gone)


def duplicate_panel_bones(arm: bpy.types.Object, mesh: bpy.types.Object) -> int:
    """Give the outer panels their own copy of the skirt bones so the layers move independently."""
    skirt = [b.name for b in arm.data.bones if arm.pose.bones[b.name].mmd_bone.name_j.startswith("スカート_")]
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    for name in skirt:
        src = eb[name]
        dup = eb.new("P_" + name)
        dup.head, dup.tail, dup.roll = src.head, src.tail, src.roll
        dup.use_deform = True
    for name in skirt:
        parent = eb[name].parent
        eb["P_" + name].parent = eb["P_" + parent.name] if parent.name in skirt else parent
    bpy.ops.object.mode_set(mode="OBJECT")
    for name in skirt:
        pb = arm.pose.bones["P_" + name]
        pb.rotation_mode = "QUATERNION"
        pb.mmd_bone.name_j = "P_" + arm.pose.bones[name].mmd_bone.name_j
    me = mesh.data
    slots = [s.material.name for s in mesh.material_slots]
    panel = np.zeros(len(me.vertices), bool)
    mi = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", mi)
    for poly, m in zip(me.polygons, mi):
        if slots[m] in PANEL_MATERIALS:
            panel[list(poly.vertices)] = True
    groups = {g.name: g for g in mesh.vertex_groups}
    moved = 0
    for name in skirt:
        src = groups.get(name)
        if src is None:
            continue
        dst = mesh.vertex_groups.new(name="P_" + name)
        for v in np.flatnonzero(panel):
            try:
                weight = src.weight(int(v))
            except RuntimeError:
                continue
            dst.add([int(v)], weight, "REPLACE")
            src.remove([int(v)])
            moved += 1
    return moved


def tie_width(arm: bpy.types.Object, mesh: bpy.types.Object, chain: list[str]) -> list[float]:
    """Half width of the tie at each D bone from the vertices it dominates."""
    index = {vg.index: vg.name for vg in mesh.vertex_groups}
    xs: dict[str, list[float]] = {b: [] for b in chain}
    for v in mesh.data.vertices:
        best = max(((index.get(e.group), e.weight) for e in v.groups if index.get(e.group) in xs), key=lambda t: t[1], default=None)
        if best and best[1] > 0.5:
            xs[best[0]].append(v.co.x)
    return [max(0.008, 0.5 * (max(x) - min(x))) if len(x) > 3 else 0.012 for x in (xs[b] for b in chain)]


def rig_snapshot(arm: bpy.types.Object, mesh: bpy.types.Object, rigid: RigidBodies) -> RigSnapshot:
    """Snapshot the armature at the bind pose."""
    bones = arm.data.bones
    names = [b.name for b in bones]
    index = {n: i for i, n in enumerate(names)}
    J = {pb.mmd_bone.name_j: pb.name for pb in arm.pose.bones if pb.mmd_bone.name_j}
    chain = [J[f"D{k}"] for k in range(1, 10)] if all(f"D{k}" in J for k in range(1, 10)) else []
    return RigSnapshot(
        names=names,
        name_j=[arm.pose.bones[n].mmd_bone.name_j for n in names],
        parent=[index[b.parent.name] if b.parent else -1 for b in bones],
        children=[[c.name for c in b.children] for b in bones],
        head=np.array([b.head_local for b in bones]),
        tail=np.array([b.tail_local for b in bones]),
        matrix=np.array([np.array(b.matrix_local) for b in bones]),
        world=np.array(arm.matrix_world),
        tie_width=tie_width(arm, mesh, chain) if chain else [],
        radius=rigid.radius,
        colliders=rigid.colliders,
        bodies=rigid.by_bone,
    )


def record_poses(scene: bpy.types.Scene, arm: bpy.types.Object, bones: list[str], frames: list[int]) -> Array:
    """Armature-space deltas (posed @ rest^-1) of the given bones for every frame: [F, B, 4, 4]."""
    rest_inv = [arm.data.bones[b].matrix_local.inverted() for b in bones]
    out = np.zeros((len(frames), len(bones), 4, 4))
    for k, f in enumerate(frames):
        scene.frame_set(f)
        for j, b in enumerate(bones):
            out[k, j] = np.array(arm.pose.bones[b].matrix @ rest_inv[j])
    return out
