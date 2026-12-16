"""Shows a run's garment mesh in place of the skinned skirt and overlay.

The run holds the sheets' positions per frame and the rendered topology:
every rendered triangle remembers its source PMX triangle and its corners' barycentric coordinates there,
so UVs and materials come from the PMX mesh in the scene.
A mask hides the same parts of the skinned body while the garment is shown.
Blender and Luminous recompute normals from the positions.
"""

from __future__ import annotations

from typing import Any

import bpy
import numpy as np

from lms.blender.playing.bone_playback import armature
from lms.blender.playing.runs import RunData
from lms.interop.garment_embedding import render_positions

OBJECT = "Garment (M08)"  # names in saved scenes
GROUP = "m08_garment"
MASK = "M08 garment mask"


def body_object(scene: bpy.types.Scene) -> bpy.types.Object:
    meshes = [o for o in scene.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)]
    return max(meshes, key=lambda o: len(o.data.vertices))


def check(scene: bpy.types.Scene, run: RunData) -> None:
    """Raise ValueError if the garment was cut from another body mesh, or simulated at another scale."""
    assert run.garment is not None
    body, garment = body_object(scene), run.garment
    body.data.calc_loop_triangles()
    if garment["garment_render_source"].max() >= len(body.data.loop_triangles) or garment["garment_mask_vertices"].max() >= len(body.data.vertices):
        raise ValueError(f"{run.name} holds a garment of another body mesh")
    used = {str(garment["garment_materials"][i]) for i in np.unique(garment["garment_render_material"])}
    if absent := used - set(_materials(body)):
        raise ValueError(f"{run.name} needs materials this body lacks: {', '.join(sorted(absent))}")
    if not np.allclose(garment["garment_world"][:3, :3], np.array(armature(scene).matrix_world)[:3, :3], atol=1e-5):
        raise ValueError(f"{run.name} was simulated at another scale or orientation than this scene")


def positions(garment: dict[str, Any], k: int) -> np.ndarray:
    """Rendered vertices in armature space, where the object lives, at position k of the run."""
    world = garment["garment_world"]
    return (render_positions(garment, k) - world[:3, 3]) @ np.linalg.inv(world[:3, :3]).T


def build(scene: bpy.types.Scene, run: RunData) -> bpy.types.Object:
    """The garment as a hidden object with the PMX materials and UVs, replacing an earlier one."""
    assert run.garment is not None
    garment, body = run.garment, body_object(scene)
    body.data.calc_loop_triangles()
    loops = np.zeros(len(body.data.loop_triangles) * 3, np.int32)
    body.data.loop_triangles.foreach_get("loops", loops)
    uv = np.zeros(len(body.data.loops) * 2, np.float32)
    body.data.uv_layers.active.data.foreach_get("uv", uv)
    source_uv = uv.reshape(-1, 2)[loops.reshape(-1, 3)[garment["garment_render_source"]]]
    corner_uv = np.einsum("tkj,tjc->tkc", garment["garment_render_corner_bary"].astype(np.float64), source_uv)

    vertices, triangles = positions(garment, 0), garment["garment_render_tri"]
    used = np.unique(garment["garment_render_material"])
    mesh = bpy.data.meshes.new(OBJECT)
    mesh.vertices.add(len(vertices))
    mesh.vertices.foreach_set("co", vertices.astype(np.float32).ravel())
    mesh.loops.add(len(triangles) * 3)
    mesh.loops.foreach_set("vertex_index", triangles.astype(np.int32).ravel())
    mesh.polygons.add(len(triangles))
    mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * len(triangles), 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(len(triangles), 3, np.int32))
    mesh.polygons.foreach_set("material_index", np.searchsorted(used, garment["garment_render_material"]).astype(np.int32))
    mesh.update()
    mesh.uv_layers.new(name=body.data.uv_layers.active.name).data.foreach_set("uv", corner_uv.astype(np.float32).ravel())
    materials = _materials(body)
    for i in used:
        mesh.materials.append(materials[str(garment["garment_materials"][i])])
    mesh.polygons.foreach_set("use_smooth", np.ones(len(triangles), bool))

    remove(scene)
    obj = bpy.data.objects.new(OBJECT, mesh)
    scene.collection.objects.link(obj)
    obj.parent = armature(scene)
    obj.matrix_parent_inverse.identity()
    obj.hide_viewport = obj.hide_render = True
    body.vertex_groups.new(name=GROUP).add(garment["garment_mask_vertices"].tolist(), 1.0, "REPLACE")
    mask = body.modifiers.new(MASK, "MASK")
    mask.vertex_group = GROUP
    mask.invert_vertex_group = True
    mask.show_viewport = mask.show_render = False
    return obj


def _materials(body: bpy.types.Object) -> dict[str, bpy.types.Material]:
    """Materials of the body by PMX name."""
    materials = [slot.material for slot in body.material_slots if slot.material is not None]
    return {(m.mmd_material.name_j if getattr(m, "mmd_material", None) else "") or m.name: m for m in materials}


def remove(scene: bpy.types.Scene) -> None:
    """Delete the garment and show the skinned one again."""
    if obj := bpy.data.objects.get(OBJECT):
        mesh = obj.data
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
    body = body_object(scene)
    if mask := body.modifiers.get(MASK):
        body.modifiers.remove(mask)
    if group := body.vertex_groups.get(GROUP):
        body.vertex_groups.remove(group)


def apply(scene: bpy.types.Scene, run: RunData, frame: int, muted: bool) -> None:
    """Pose the garment, or show the skinned one where the run has no frame or the garment is muted."""
    obj = bpy.data.objects.get(OBJECT)
    if obj is None or run.garment is None:
        return
    k = run.position(frame)
    shown = k is not None and not muted
    if obj.hide_render == shown:  # only on a change: visibility makes Blender rebuild its scene graph
        obj.hide_viewport = obj.hide_render = not shown
        mask = body_object(scene).modifiers[MASK]
        mask.show_viewport = mask.show_render = shown
    if shown:
        obj.data.vertices.foreach_set("co", positions(run.garment, k).astype(np.float32).ravel())
        obj.data.update()
