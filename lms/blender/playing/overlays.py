"""Viewport-only wires of what was simulated: guide particles and the capsules they collided with."""

from __future__ import annotations

from typing import Any

import bpy
import numpy as np
from mathutils import Matrix

from lms.blender.playing import scene_store
from lms.blender.playing.bone_playback import armature
from lms.blender.playing.runs import RunData

GUIDES = "XPBD Guides"
PROXIES = "XPBD Proxies"


def visible(name: str) -> bool:
    obj = bpy.data.objects.get(name)
    return obj is not None and not obj.hide_viewport


def show_guides(scene: bpy.types.Scene, run: RunData, show: bool) -> None:
    """A wire mesh of the simulated guide particles, parented to the armature."""
    if show and GUIDES not in bpy.data.objects and run.guides is not None and run.guide_edges is not None:
        mesh = bpy.data.meshes.new(GUIDES)
        mesh.from_pydata(run.guides[0].astype(float).tolist(), run.guide_edges.tolist(), [])
        obj = bpy.data.objects.new(GUIDES, mesh)
        scene.collection.objects.link(obj)
        obj.parent = armature(scene)
        _as_wire(obj)
    if GUIDES in bpy.data.objects:
        bpy.data.objects[GUIDES].hide_viewport = not show
        move_guides(run, scene.frame_current)


def move_guides(run: RunData, frame: int) -> None:
    """Outside the run the wires collapse to a point instead of showing a neighbouring frame."""
    if not visible(GUIDES) or run.guides is None:
        return
    k, obj = run.position(frame), bpy.data.objects[GUIDES]
    points = run.guides[k] if k is not None else np.zeros_like(run.guides[0])
    obj.data.vertices.foreach_set("co", points.astype(np.float32).ravel())
    obj.data.update()


def show_proxies(scene: bpy.types.Scene, run: RunData | None, show: bool) -> None:
    """The capsules the simulation collided with (PMX or fitted), each carried by its bone."""
    if show and PROXIES not in bpy.data.objects:
        stored = scene_store.stored(scene)
        _build_proxies(scene, run.colliders if run is not None else stored["colliders"] if stored else [])
    for obj in _proxy_objects():
        obj.hide_viewport = not show


def rebuild(scene: bpy.types.Scene, run: RunData) -> None:
    """Show the same overlays for another run."""
    guides, proxies = visible(GUIDES), visible(PROXIES)
    clear()
    if guides:
        show_guides(scene, run, True)
    if proxies:
        show_proxies(scene, run, True)


def clear() -> None:
    for obj in _proxy_objects() + [o for o in (bpy.data.objects.get(GUIDES),) if o]:
        mesh = obj.data
        bpy.data.objects.remove(obj)
        if mesh is not None:
            bpy.data.meshes.remove(mesh)


def _proxy_objects() -> list[bpy.types.Object]:
    return [o for o in bpy.data.objects if o.get("xpbd_proxy") or o.name == PROXIES]


def _as_wire(obj: bpy.types.Object) -> None:
    obj.display_type = "WIRE"
    obj.show_in_front = True
    obj.hide_render = True


def _build_proxies(scene: bpy.types.Scene, colliders: list[dict[str, Any]]) -> None:
    arm = armature(scene)
    root = bpy.data.objects.new(PROXIES, None)
    scene.collection.objects.link(root)
    root.hide_render = True
    for c in colliders:
        mesh = capsule_mesh(c["name"], c["radius"], c["half"], c["axis"])
        mesh.transform(Matrix(np.array(c["rest"]).tolist()))  # armature space, like the skin
        child = bpy.data.objects.new(f"proxy {c['name']}", mesh)
        scene.collection.objects.link(child)
        child.parent = arm
        _as_wire(child)
        child.vertex_groups.new(name=c["bone"]).add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
        child.modifiers.new("armature", "ARMATURE").object = arm
        child["xpbd_proxy"] = True


def capsule_mesh(name: str, radius: float, half: float, axis: int, rows: int = 6, cols: int = 12) -> bpy.types.Mesh:
    """A wire capsule along local axis `axis`, centred at the origin."""
    verts, edges = [], []
    rings = []
    for end in (-1, 1):
        for k in range(rows + 1):
            phi = (k / rows) * (np.pi / 2)
            z = end * (half + radius * np.sin(phi)) if end > 0 else -(half + radius * np.sin(phi))
            r = radius * np.cos(phi)
            ring = []
            for j in range(cols):
                a = 2 * np.pi * j / cols
                p = [r * np.cos(a), r * np.sin(a), z]
                local = [0.0, 0.0, 0.0]
                others = [i for i in range(3) if i != axis]
                local[others[0]], local[others[1]], local[axis] = p[0], p[1], p[2]
                ring.append(len(verts))
                verts.append(local)
            rings.append(ring)
            edges += [(ring[j], ring[(j + 1) % cols]) for j in range(cols)]
    for j in range(cols):
        line = [r[j] for r in rings]
        edges += list(zip(line, line[1:]))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, edges, [])
    return mesh
