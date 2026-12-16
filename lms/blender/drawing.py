"""Draws measurements of the current frame over the viewport, with a legend.

The lines are drawn by the viewport itself. They are no objects, so neither F12 nor Luminous can see them.
Nothing here reads a file or starts a process; lms/blender/workers/measuring.py does.
"""

from __future__ import annotations

from typing import Any

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix

from lms.blender.playing import playback
from lms.blender.workers import measuring
from lms.blender.workers.measuring import Key, Measurement

Color = tuple[float, float, float, float]
# Apart for common colour vision deficiencies; the legend also names each in words.
GARMENT_EDGE, THIGH_EDGE, TOUCH = (0.95, 0.40, 0.00, 1.0), (0.25, 0.70, 1.00, 1.0), (1.00, 0.90, 0.20, 1.0)
SHORTER, REST, LONGER = np.array((0.10, 0.45, 0.95)), np.array((0.72, 0.72, 0.72)), np.array((0.90, 0.20, 0.10))
PARTS = (("cloth_crossing", GARMENT_EDGE, "garment edges through a thigh"), ("thigh_crossing", THIGH_EDGE, "thigh edges through the garment"),
         ("cloth_touching", TOUCH, "garment edges only touching"), ("thigh_touching", TOUCH, "thigh edges only touching"))

_batches: dict[tuple[Key, str, float], Any] = {}


def strain_colors(strain: np.ndarray, scale: float) -> np.ndarray:
    """[edge, 4]: blue when shorter, grey at rest, red when longer, full at ±scale. Edges near rest are faint."""
    t = np.clip(strain / scale, -1, 1)[:, None]
    end = np.where(t < 0, SHORTER, LONGER)
    return np.concatenate((REST + np.abs(t) * (end - REST), 0.2 + 0.8 * np.abs(t)), 1)


def draw_lines() -> None:
    """Viewport callback in world space."""
    scene = bpy.context.scene
    if not hasattr(scene, "lms_show_strain"):
        return
    found, key = measuring.measurement(scene), measuring.key_now(scene)
    if found is None or key is None:
        return
    arm = playback.armature(scene)
    viewport = gpu.state.viewport_get()
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("NONE" if scene.lms_xray else "LESS_EQUAL")
    gpu.matrix.push()
    gpu.matrix.multiply_matrix(Matrix(arm.matrix_world))
    if scene.lms_show_strain and found.strain is not None and len(found.strain):
        shader = gpu.shader.from_builtin("POLYLINE_SMOOTH_COLOR")
        scale = scene.lms_strain_scale / 100
        batch = _batch((key, "strain", scale), shader, found.strain_segments, lambda: np.repeat(strain_colors(found.strain, scale), 2, 0))
        _draw(shader, batch, viewport, 1.6)
    if scene.lms_show_crossings:
        for name, color, _ in PARTS:
            if len(found.segments.get(name, ())):
                shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
                shader.bind()
                shader.uniform_float("color", color)
                _draw(shader, _batch((key, name, 0.0), shader, found.segments[name], None), viewport, 3.5)
    gpu.matrix.pop()
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def _batch(key: tuple[Key, str, float], shader: Any, segments: np.ndarray, colors: Any) -> Any:
    if key not in _batches:
        for old in [k for k in _batches if k[0] != key[0] or (k[1] == key[1] and k != key)]:
            del _batches[old]
        content = {"pos": segments.reshape(-1, 3).astype(np.float32)}
        if colors is not None:
            content["color"] = colors().astype(np.float32)
        _batches[key] = batch_for_shader(shader, "LINES", content)
    return _batches[key]


def _draw(shader: Any, batch: Any, viewport: tuple[float, ...], width: float) -> None:
    shader.bind()
    shader.uniform_float("viewportSize", viewport[2:])
    shader.uniform_float("lineWidth", width * bpy.context.preferences.system.ui_scale)
    batch.draw(shader)


def legend(scene: bpy.types.Scene) -> list[tuple[Color | None, str]]:
    """Text lines for the corner of the viewport, with the colour each explains."""
    run, frame = playback.current(scene), scene.frame_current
    if run is None:
        return []
    if run.position(frame) is None:
        return [(None, f"Frame {frame}: no physics here. {run.name} covers {run.frames}")]
    if not measuring.wanted(scene):
        return []
    slot = "A " if str(run.path) == scene.xpbd_slot_a else "B " if str(run.path) == scene.xpbd_slot_b else ""
    lines: list[tuple[Color | None, str]] = [(None, f"Frame {frame}   {slot}{run.name}")]
    found = measuring.measurement(scene)
    if found is None:
        return [*lines, (None, measuring.status(scene))]
    if scene.lms_show_crossings:
        if found.segments:
            lines.append((None, "Crossings: rendered garment and thigh skin"))
            lines += [(color, f"{len(found.segments[name])} {words}") for name, color, words in PARTS]
        else:
            lines.append((None, f"Crossings unavailable: {found.unavailable.get('crossings', 'not measured')}"))
    if scene.lms_show_strain:
        lines += _strain_legend(found, scene.lms_strain_scale)
    return lines


def _strain_legend(found: Measurement, scale: float) -> list[tuple[Color | None, str]]:
    if found.strain is None or found.strain_edges is None or found.strain_rest is None or not len(found.strain):
        return [(None, f"Strain unavailable: {found.unavailable.get('strain', 'no edge has a rest length')}")]
    lines: list[tuple[Color | None, str]] = [(None, "Strain: edges of the simulated sheets, change of rest length"),
                                             ((*SHORTER, 1), f"-{scale:g}% or shorter"), ((*REST, 1), "0%"), ((*LONGER, 1), f"+{scale:g}% or longer")]
    for k, word in ((int(found.strain.argmax()), "Longest"), (int(found.strain.argmin()), "Shortest")):
        a, b = found.strain_edges[k]
        lines.append((None, f"{word} {100 * found.strain[k]:+.1f}%, edge {a}-{b}, {1000 * found.strain_rest[k]:.1f} mm at rest"))
    if found.without_rest:
        lines.append((None, f"{found.without_rest} edges have no rest length and are not drawn"))
    return lines


def draw_legend() -> None:
    """Viewport callback in pixels."""
    scene = bpy.context.scene
    lines = legend(scene) if hasattr(scene, "lms_show_strain") else []
    if not lines:
        return
    scale = bpy.context.preferences.system.ui_scale
    region, size = bpy.context.region, 13 * scale
    left = 20 * scale + (next((r.width for r in bpy.context.area.regions if r.type == "TOOLS"), 0))
    overlay = bpy.context.space_data.overlay
    blender_text = 70 * scale if overlay.show_overlays and overlay.show_text else 0
    y = region.height - 90 * scale - blender_text
    blf.size(0, size)
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 5, 0, 0, 0, 0.9)
    for color, text in lines:
        x = left
        if color is not None:
            blf.color(0, *color)
            blf.position(0, x, y, 0)
            blf.draw(0, "■")
            x += 1.5 * size
        blf.color(0, 1, 1, 1, 1)
        blf.position(0, x, y, 0)
        blf.draw(0, text)
        y -= 1.5 * size
    blf.disable(0, blf.SHADOW)


# ---------------------------------------------------------------------------
# Lifetime

_handles: list[Any] = []


def register() -> None:
    if not _handles and not bpy.app.background:
        add = bpy.types.SpaceView3D.draw_handler_add
        _handles.extend((add(draw_lines, (), "WINDOW", "POST_VIEW"), add(draw_legend, (), "WINDOW", "POST_PIXEL")))


def clear() -> None:
    """Release the buffers, as before another file opens."""
    _batches.clear()
