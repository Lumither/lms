"""A floor that receives shadows.

An ordinary mesh tagged with a stand material,
so key-light shadows, contact shadows, ambient occlusion and bounce come from the renderer's existing ray queries.
"""

from __future__ import annotations

import math

import bpy

GROUND = "M06 Ground"  # object name in saved scenes
PART = 31  # Stand.00, the still's stand-top material


def shown() -> bool:
    floor = bpy.data.objects.get(GROUND)
    return floor is not None and not floor.hide_render


def show(scene: bpy.types.Scene, visible: bool) -> None:
    """Show or hide the floor. The camera and the character stay where they are."""
    floor = bpy.data.objects.get(GROUND) or (_add(scene) if visible else None)
    if floor is not None:
        floor.hide_render = floor.hide_viewport = not visible


def _add(scene: bpy.types.Scene, radius: float = 1.6) -> bpy.types.Object:
    """A disc at the MMD floor, z = 0."""
    mesh = bpy.data.meshes.new(GROUND)
    n = 96
    verts = [(0.0, 0.0, 0.0)] + [(radius * math.cos(2 * math.pi * k / n), radius * math.sin(2 * math.pi * k / n), 0.0) for k in range(n)]
    faces = [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)]
    mesh.from_pydata(verts, [], faces)
    mesh.uv_layers.new(name="UVMap")
    mesh.update()
    obj = bpy.data.objects.new(GROUND, mesh)
    obj["luminousPart"] = PART
    scene.collection.objects.link(obj)
    return obj
