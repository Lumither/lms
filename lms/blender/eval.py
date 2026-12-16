"""Opens Eval on a request: `eval REQUEST.json`, see lms.evaluation.request.Request.

This is the whole start of a session, in order.
What happens afterwards is in playing/ (frames), camera.py (shots), workers/ (bakes and measurements outside Blender),
drawing.py (their results) and ui/ (the panels).
"""

from __future__ import annotations

from pathlib import Path

import bpy

from lms.assets import YYBBone
from lms.blender import camera, ground, luminous, session
from lms.blender.building.staging import ROOT_SCALE
from lms.blender.playing import playback, scene_store
from lms.blender.playing.bone_playback import armature
from lms.blender.stage import open_scene
from lms.blender.ui import bookmarks, panel, workbench
from lms.blender.workers import measuring
from lms.evaluation.request import Overlay, Renderer, Request
from lms.evaluation.shots import GROUND_SHOT, View
from lms.frames import Frames


def main(arguments: list[str]) -> int:
    request = Request.from_json(Path(arguments[0]).read_text(encoding="utf-8"))
    session.register()
    scene = open_scene(request.scene, request.source)
    scene_store.store_clip(scene, request.character, request.motion, scene_store.clip(scene).frames)
    workbench.read_windows(scene)
    if request.source == "run":
        show_runs(scene, request.runs)
    elif saved := playback.saved_path(scene):  # an older scene that was saved with a run
        panel.show(scene, saved)

    playback.set_review(scene, requested_review(scene, request))
    scene.lock_frame_selection_to_range = True
    scene.frame_set(playback.review(scene).first)
    if request.frame is not None:
        playback.go_to(scene, request.frame)
    bookmarks.load(scene, request.bookmarks)
    ground.show(scene, request.ground)
    if shot := request.camera or (GROUND_SHOT if request.ground else None):
        camera.set_shot(scene, shot)
    scene.lms_show_crossings, scene.lms_show_strain = Overlay.CROSSINGS in request.overlays, Overlay.STRAIN in request.overlays
    panel.sync(scene)

    use_luminous = request.renderer is Renderer.LUMINOUS and try_luminous(scene)
    if not bpy.app.background:
        bpy.app.timers.register(lambda: arrange_window(request, use_luminous), first_interval=0.5)
    playing = playback.source(scene)
    print(f"eval      {playing.name}, frames {playing.coverage}, review {playback.review(scene)}, at {scene.frame_current}")
    return 0


def show_runs(scene: bpy.types.Scene, paths: tuple[Path, ...]) -> None:
    """Put the runs in slots A and B and show the first. Both are checked now, so switching cannot fail later."""
    for slot, path in reversed(list(zip("ab", paths))):
        panel.show(scene, path)
        setattr(scene, f"xpbd_slot_{slot}", str(path.resolve()))
    scene.xpbd_previous = ""


def requested_review(scene: bpy.types.Scene, request: Request) -> Frames:
    """Raises ValueError if the source does not cover what was asked for."""
    coverage = playback.source(scene).coverage
    if request.source == "bullet":
        # Its frames before the preview range are warm-up.
        coverage = playback.review(scene)
        if request.review == "full" and tuple(scene.get("m03_full_range", ())) != (coverage.first, coverage.last):
            raise ValueError("Full playback needs a full bake: python -m lms bullet --frames full")
    if request.review in ("full", "stored"):
        return coverage
    wanted = scene_store.clip(scene).motion.frames(request.review)
    if not coverage.covers(wanted):
        raise ValueError(f"Frames {wanted} are outside {coverage}")
    return wanted


def try_luminous(scene: bpy.types.Scene) -> bool:
    try:
        luminous.activate(scene)
    except RuntimeError as error:
        print(f"renderer  staying in Solid. {error}")
        return False
    return True


def arrange_window(request: Request, use_luminous: bool) -> None:
    """Set up the view once the file and the new window's context both exist."""
    context = bpy.context
    window = context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    scene = context.scene
    with context.temp_override(window=window, area=area, region=region):
        space = context.space_data
        space.overlay.show_overlays = False  # bones and lights; measurements and guides are drawn regardless
        space.show_region_ui = True
        space.shading.type = "SOLID"
        space.shading.color_type = "TEXTURE"
        camera.look(space, View.FRONT)
        space.region_3d.view_distance = 2.35 * ROOT_SCALE * max(1, region.width / max(1, region.height)) * space.lens / 72
        if request.camera is not None or request.ground:
            space.region_3d.view_perspective = "CAMERA"
        elif request.source == "motion" and request.review == "full":
            camera.follow(space, scene, YYBBone.CENTER)
        else:
            target = armature(scene).matrix_world @ camera.bone(scene, YYBBone.CENTER).head
            target.z = 0.85 * ROOT_SCALE
            space.region_3d.view_location = target
        if use_luminous:
            space.shading.type = "RENDERED"
        measuring.overlays_changed()
        if request.frame is None and not context.screen.is_animation_playing:
            bpy.ops.screen.animation_play()
