"""Records the character's skinned surface for contact, the garment and measurements.

    record_surface PLAYER.blend OUT.npz

Deform-bone matrices of every frame, with weights, triangles and body regions.
Linear blend skinning from them reproduces Blender's evaluated mesh.
The player scene is staged like the rig recording, so both recordings share one space.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import addon_utils
import bpy
import numpy as np

from lms.assets import YYB_RIG
from lms.blender.building.mmd import character
from lms.motion.character import SIMULATED

# Body regions by bone name (MMD Japanese names); first match wins.
REGIONS = (
    ("指", "finger"), ("手首", "hand"), ("ひじ", "forearm"), ("手捩", "forearm"), ("腕捩", "upperarm"),
    ("腕", "upperarm"), ("肩", "shoulder"), ("ひざ", "shin"), ("足首", "foot"), ("つま先", "foot"), ("足先", "foot"),
    ("足", "thigh"), ("下半身", "hips"), ("上半身", "torso"), ("胸", "torso"), ("首", "neck"), ("頭", "head"),
    ("目", "head"), ("舌", "head"),
)
COLLIDE_MATERIALS = YYB_RIG.collision_materials
SLEEVE_MATERIALS = YYB_RIG.sleeve_materials
CHECK_FRAMES = (0, 167, 1392, 2921, 5443)  # evaluated positions stored to test the skinning against; those the motion has


def region_of(name_j: str) -> str:
    if name_j.startswith(("右x", "左x")):
        return "sleeve"
    for key, label in REGIONS:
        if key in name_j:
            return label
    return "other"


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="record_surface")
    parser.add_argument("scene", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(arguments)
    addon_utils.enable("bl_ext.user_default.mmd_tools", default_set=True)
    bpy.ops.wm.open_mainfile(filepath=str(args.scene.resolve()))
    scene = bpy.context.scene
    arm, mesh = character(scene)
    me = mesh.data
    if not np.allclose(np.array(mesh.matrix_world), np.array(arm.matrix_world), atol=1e-6):
        raise ValueError("Mesh and armature transforms differ; skinning would need the relative matrix")
    name_j = {pb.name: pb.mmd_bone.name_j for pb in arm.pose.bones}
    deform = [g.name for g in mesh.vertex_groups if g.name in arm.data.bones and arm.data.bones[g.name].use_deform]
    column = {name: k for k, name in enumerate(deform)}
    group_bone = {g.index: column[g.name] for g in mesh.vertex_groups if g.name in column}
    V = len(me.vertices)
    wi, ww = np.zeros((V, 4), np.int32), np.zeros((V, 4), np.float32)
    dropped = 0
    for v in me.vertices:
        inf = sorted(((g.weight, group_bone[g.group]) for g in v.groups if g.group in group_bone and g.weight > 0), reverse=True)
        dropped += max(0, len(inf) - 4)
        for k, (w, b) in enumerate(inf[:4]):
            wi[v.index, k], ww[v.index, k] = b, w
    rest = np.array([v.co[:] for v in me.vertices], np.float64)
    # Triangulate with Blender's own loop triangles, so the faces match the rendered mesh.
    me.calc_loop_triangles()
    tris = np.array([t.vertices[:] for t in me.loop_triangles], np.int32)
    tri_poly = np.array([t.polygon_index for t in me.loop_triangles], np.int32)
    poly_mat = np.array([p.material_index for p in me.polygons], np.int32)
    tri_material = poly_mat[tri_poly]
    materials = [s.material.name for s in mesh.material_slots]
    bone_region = np.array([region_of(name_j[b]) for b in deform])
    simulated = np.array([name_j[b].startswith(SIMULATED) for b in deform])
    vert_sim = (simulated[wi] & (ww > 0.05)).any(1)
    dominant = wi[np.arange(V), ww.argmax(1)]
    regions = sorted(set(bone_region))
    tri_region_name = np.where(np.isin(np.array(materials)[tri_material], SLEEVE_MATERIALS), "sleeve",
                               bone_region[dominant[tris[:, 0]]])
    tri_region = np.array([regions.index(r) if r in regions else len(regions) for r in tri_region_name], np.int32)
    if "sleeve" not in regions:
        regions.append("sleeve")
        tri_region = np.array([regions.index(r) for r in tri_region_name], np.int32)
    collide = np.isin(np.array(materials)[tri_material], COLLIDE_MATERIALS) & ~vert_sim[tris].any(1)
    print(f"surface   {V} vertices, {len(tris)} triangles, {collide.sum()} collision triangles, {len(deform)} deform bones, "
          f"{dropped} influences beyond four dropped")

    frames = list(range(scene.frame_start, scene.frame_end + 1))
    rest_inv = [arm.data.bones[n].matrix_local.inverted() for n in deform]
    skin = np.zeros((len(frames), len(deform), 3, 4), np.float32)
    t = time.perf_counter()
    for k, f in enumerate(frames):
        scene.frame_set(f)
        for j, n in enumerate(deform):
            skin[k, j] = np.array(arm.pose.bones[n].matrix @ rest_inv[j])[:3]
    print(f"skin      {len(frames)} frames x {len(deform)} bones in {time.perf_counter() - t:.0f} s")
    check_frames = [f for f in CHECK_FRAMES if f in frames]
    check_positions = np.zeros((len(check_frames), V, 3), np.float32)
    for k, f in enumerate(check_frames):
        scene.frame_set(f)
        evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        check_positions[k] = np.array([v.co[:] for v in evaluated.vertices], np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, rest=rest, tris=tris, tri_material=tri_material, tri_region=tri_region, collide=collide,
                        weights_index=wi, weights=ww, bones=np.array(deform), bones_j=np.array([name_j[n] for n in deform]),
                        skin=skin, frames=np.array(frames), materials=np.array(materials), regions=np.array(regions),
                        check_frames=np.array(check_frames), check_positions=check_positions, world=np.array(arm.matrix_world))
    print(f"saved     {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")
    return 0
