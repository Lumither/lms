"""Eval in a real Blender window, which this script drives and closes. Screenshots go to build/logs.

    uv run python -m tests.blender eval-window

Runs after lms.blender.eval opened a mesh-cloth run in A and a lattice run in B on frame 4817, in Solid, with both overlays.
It shows that things draw and stay consistent. Whether they feel right needs a person.
"""

from __future__ import annotations

import statistics
import tempfile
import time
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import bpy
import numpy as np

from lms.blender import camera
from lms.blender.playing import playback
from lms.blender.playing.bone_playback import armature
from lms.blender.ui import bookmarks, panel, workbench
from lms.blender.workers import measuring
from lms.evaluation.shots import Camera
from lms.workspace.paths import BUILD

LOGS = BUILD / "logs"
RESULTS: list[str] = []
DRAWN: set[str] = set()
DRAW_ERRORS: list[str] = []


def note(name: str, ok: bool, detail: object = "") -> None:
    line = f"{'ok  ' if ok else 'FAIL'} {name}{f': {detail}' if detail != '' else ''}"
    print(line, flush=True)
    RESULTS.append(line)


def view() -> dict[str, Any]:
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    return dict(window=window, area=area, region=next(r for r in area.regions if r.type == "WINDOW"), space_data=area.spaces[0])


def do(operation: Callable[..., None], value: str = "") -> set[str]:
    """Press a button of the sidebar."""
    with bpy.context.temp_override(**view()):
        return bpy.ops.lms.do(operation=operation.__name__, value=value)


def redraw(times: int = 1) -> None:
    with bpy.context.temp_override(**view()):
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=times)


def screenshot(name: str) -> np.ndarray:
    path = LOGS / f"eval-{name}.png"
    redraw(2)
    with bpy.context.temp_override(**view()):
        bpy.ops.screen.screenshot(filepath=str(path))
    image = bpy.data.images.load(str(path))
    pixels = np.array(image.pixels[:])
    bpy.data.images.remove(image)
    return pixels


def open_panels() -> None:
    """Show every Eval panel opened in the sidebar's active tab, and record what fails to draw."""
    def recorded(original: Callable[..., None], name: str) -> Callable[..., None]:
        def draw(self: Any, context: bpy.types.Context) -> None:  # Blender requires exactly (self, context)
            DRAWN.add(name)
            try:
                original(self, context)
            except Exception:  # noqa: BLE001 - any failure is a result
                DRAW_ERRORS.append(f"{name}: {traceback.format_exc().splitlines()[-1]}")
        return draw

    classes = [c for c in (*workbench.CLASSES, *panel.CLASSES) if issubclass(c, bpy.types.Panel)]
    sidebar = next(r for r in view()["area"].regions if r.type == "UI")
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    for cls in sorted(classes, key=lambda c: hasattr(c, "bl_parent_id")):  # parents first
        cls.draw = recorded(cls.draw, cls.__name__)
        cls.bl_category = sidebar.active_panel_category or "Eval"  # Python cannot choose the tab
        cls.bl_options = set()
        bpy.utils.register_class(cls)
    redraw(2)
    note("every panel draws", not DRAW_ERRORS and DRAWN == {c.__name__ for c in classes}, "; ".join(DRAW_ERRORS) or f"{len(DRAWN)} panels")


def matrix() -> np.ndarray:
    return np.array(view()["space_data"].region_3d.view_matrix)


def seconds_per_frame(scene: bpy.types.Scene, frames: range) -> str:
    times = []
    for frame in frames:
        began = time.perf_counter()
        scene.frame_set(frame)
        redraw()
        times.append(1000 * (time.perf_counter() - began))
    return f"median {statistics.median(times):.1f} ms, worst {max(times):.1f} ms over {len(times)} frames"


def wait(done: Callable[[], bool], limit: float = 60) -> Iterator[float]:
    until = time.time() + limit
    while not done() and time.time() < until:
        yield 0.25


def steps() -> Iterator[float]:
    """The session. Each yield lets Blender run its own timers and redraw for so many seconds."""
    scene = bpy.context.scene
    a, b = scene.xpbd_slot_a, scene.xpbd_slot_b
    space = view()["space_data"]
    notes = Path(tempfile.mkdtemp()) / "notes.json"
    bookmarks.path = lambda _scene: notes  # leave the user's notes alone
    note("opens paused on the requested frame", scene.frame_current == 4817 and not bpy.context.screen.is_animation_playing)
    open_panels()

    yield from wait(lambda: measuring.measurement(scene) is not None)
    note("the frame is measured without being asked again", measuring.measurement(scene) is not None, measuring.status(scene))
    with_overlays = screenshot("overlays")
    scene.lms_show_crossings = scene.lms_show_strain = False
    without = screenshot("plain")
    changed = int((np.abs(with_overlays - without).reshape(-1, 4)[:, :3].max(1) > 0.1).sum())
    note("the overlays are visible", changed > 500, f"{changed} pixels change")

    # Following belongs to the viewport, tracking to the shot
    camera.set_shot(scene, Camera.track("左足", height=0.9))
    do(workbench.toggle_follow)
    redraw()
    target = armature(scene).pose.bones[camera.bone(scene, "左足").name]
    centers = []
    for frame in (4817, 4700, 4790, 4817):
        scene.frame_set(frame)
        redraw()
        head = np.array([*(armature(scene).matrix_world @ target.head), 1.0])
        centers.append((matrix() @ head)[:2])
    note("the viewport follows the bone", np.ptp(np.array(centers), axis=0).max() < 1e-3, f"it moves {1000 * np.ptp(np.array(centers), axis=0).max():.3f} mm in view")
    before, shot = matrix(), camera.shot(scene)
    for run in (b, a, b, a):
        panel.show(scene, Path(run))
        redraw()
    note("A/B keeps view, frame and shot", np.allclose(matrix(), before, atol=1e-5) and scene.frame_current == 4817 and camera.shot(scene) == shot
         and space.lock_object is not None)
    do(workbench.toggle_follow)
    redraw()
    note("leaving follow keeps the view in place", np.abs(matrix() - before)[:2].max() < 2e-3, f"{1000 * np.abs(matrix() - before)[:2].max():.2f} mm")
    do(workbench.view_direction, "left")
    redraw()
    note("turning the viewport leaves the shot alone", camera.shot(scene) == shot)
    do(workbench.use_shot, "from view")
    redraw()
    direction = np.array(space.region_3d.view_rotation.to_matrix())[:, 2]
    note("the shot can be taken from the viewport", np.allclose(np.array(scene.camera.matrix_world)[:3, 2], direction, atol=1e-4))

    camera.set_shot(scene, shot)
    with bpy.context.temp_override(**view()):
        bpy.ops.view3d.view_camera()
    scene.lms_show_crossings = scene.lms_show_strain = True
    yield 0.5
    screenshot("tracked-shot")

    # Bookmarks by their buttons
    scene.lms_bookmark_label = "Thigh"
    do(workbench.add_bookmark)
    scene.frame_set(4700)
    camera.set_shot(scene, Camera())
    do(workbench.jump_to_bookmark, "0")
    note("a bookmark returns to frame and shot", scene.frame_current == 4817 and camera.shot(scene) == shot)
    scene.lms_bookmarks.clear()
    bookmarks.load(scene, ())
    note("and is there again when the notes are read", [i.name for i in scene.lms_bookmarks] == ["Thigh"])

    # Cost of a frame in this window
    with bpy.context.temp_override(**view()):
        bpy.ops.view3d.view_camera()
    scene.lms_show_crossings = scene.lms_show_strain = False
    size = f"{view()['region'].width}x{view()['region'].height}"
    note(f"Solid playback, mesh cloth, {size}", True, seconds_per_frame(scene, range(4700, 4760)))
    scene.lms_show_crossings = scene.lms_show_strain = True
    note("with both overlays on", True, seconds_per_frame(scene, range(4700, 4760)))
    scene.frame_set(4817)
    yield from wait(lambda: measuring.measurement(scene) is not None)
    note("redrawing one measured frame", True, seconds_per_frame(scene, range(4817, 4818)))
    panel.show(scene, Path(b))
    scene.lms_show_crossings = scene.lms_show_strain = False
    note("Solid playback, lattice", True, seconds_per_frame(scene, range(4700, 4760)))
    panel.show(scene, Path(a))

    # Luminous, only now
    note("Luminous was not loaded so far", not hasattr(bpy.types.Scene, "luminous"))
    eval_camera, state = scene.camera, playback.review(scene)
    note("switching to Luminous", do(workbench.use_renderer, "luminous") == {"FINISHED"} and scene.camera == eval_camera and playback.review(scene) == state)
    with bpy.context.temp_override(**view()):
        bpy.ops.view3d.view_camera()
    scene.frame_set(4817)
    scene.lms_show_crossings = scene.lms_show_strain = True
    yield 12
    screenshot("luminous")
    scene.render.resolution_percentage = 25
    scene.render.image_settings.file_format = "PNG"

    def f12(name: str) -> np.ndarray:
        scene.render.filepath = str(LOGS / f"eval-f12-{name}")
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(f"{scene.render.filepath}.png")
        pixels = np.array(image.pixels[:])
        bpy.data.images.remove(image)
        return pixels

    began = time.perf_counter()
    marked = f12("overlays-on")
    elapsed = time.perf_counter() - began
    scene.lms_show_crossings = scene.lms_show_strain = False
    clean = f12("overlays-off")
    note("F12 with Luminous ignores the overlays", np.abs(marked - clean).max() < 0.02, f"largest difference {np.abs(marked - clean).max():.4f}, {elapsed:.1f} s")
    do(workbench.use_renderer, "solid")
    redraw()
    note("back to Solid", space.shading.type == "SOLID")
    DRAW_ERRORS.clear()
    panel.show(scene, Path(b))
    redraw(2)
    note("panels draw for the lattice run", not DRAW_ERRORS, "; ".join(DRAW_ERRORS))


def drive(session: Iterator[float]) -> float | None:
    try:
        return next(session)
    except StopIteration:
        pass
    except Exception:  # noqa: BLE001 - recorded, then the window closes
        note("the session", False, traceback.format_exc())
    (LOGS / "eval-window-check.log").write_text("\n".join(RESULTS) + "\n", encoding="utf-8")
    print("eval window check:", "FAILED" if any(r.startswith("FAIL") for r in RESULTS) else "all passed", flush=True)
    bpy.ops.wm.quit_blender()
    return None


_session = steps()
bpy.app.timers.register(lambda: drive(_session), first_interval=3.0)
