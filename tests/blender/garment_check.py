"""Headless Blender check of garment playback (after lms.blender.eval opened a run):
the garment object exists with the PMX materials and UVs, the body's garment faces are masked,
scrubbing moves the garment, removing it restores the skinned skirt, and an F12 render runs.

    uv run python -m tests.blender garment
"""

from __future__ import annotations

import sys

import bpy
import numpy as np

from lms.blender.playing import garment_playback, playback

FAIL: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
    if not ok:
        FAIL.append(name)


scene = bpy.context.scene
obj = bpy.data.objects.get(garment_playback.OBJECT)
check("garment object attached", obj is not None)
body = garment_playback.body_object(scene)
check("body garment faces masked", garment_playback.MASK in body.modifiers)
if obj is not None:
    check("PMX materials on the garment", all(m is not None for m in obj.data.materials), f"{[m.name for m in obj.data.materials]}")
    check("UV layer", len(obj.data.uv_layers) == 1)
    a = np.zeros(len(obj.data.vertices) * 3)
    frames = playback.current(scene).frames
    scene.frame_set((frames.first + frames.last) // 2)
    obj.data.vertices.foreach_get("co", a)
    scene.frame_set(frames.last)
    b = np.zeros_like(a)
    obj.data.vertices.foreach_get("co", b)
    check("scrubbing moves the garment", float(np.abs(a - b).max()) > 1e-3, f"{1000 * np.abs(a - b).max():.1f} mm")
    deps = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(deps).to_mesh()
    masked = len(ev.vertices)
    body.evaluated_get(deps).to_mesh_clear()
    scene.render.resolution_percentage = 20
    check("F12 render", "FINISHED" in bpy.ops.render.render(write_still=False))
    garment_playback.remove(scene)
    deps = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(deps).to_mesh()
    check("removal restores the skinned garment", len(ev.vertices) > masked and bpy.data.objects.get(garment_playback.OBJECT) is None,
          f"{masked} -> {len(ev.vertices)} body vertices")
    body.evaluated_get(deps).to_mesh_clear()
print("garment check:", "FAILED " + ", ".join(FAIL) if FAIL else "all passed")
sys.exit(1 if FAIL else 0)
