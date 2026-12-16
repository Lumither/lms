"""Headless check of Eval with a lattice run in slot A and a mesh-cloth run in slot B, frames 4650-4850.

    uv run python -m tests.blender eval

Runs after lms.blender.eval has opened both. Notes are redirected to a temporary file.
What it cannot check is drawing, viewport navigation and Luminous; window_check.py and a person do.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np

from lms.assets import YYBBone
from lms.blender import camera, drawing, ground, session
from lms.blender.playing import garment_playback, overlays, playback, runs
from lms.blender.playing.bone_playback import armature
from lms.blender.ui import bookmarks, panel, workbench
from lms.blender.workers import baking, measuring
from lms.evaluation.shots import DEFAULT_SHOT, GROUND_SHOT, Bookmark, Camera, View
from lms.frames import Frames

FAILED: list[str] = []
REVIEW = Frames(4650, 4850)


def check(name: str, ok: bool, detail: object = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{f': {detail}' if detail != '' else ''}", flush=True)
    if not ok:
        FAILED.append(name)


def refused(action, *arguments: object, **options: object) -> str:  # noqa: ANN001
    try:
        action(*arguments, **options)
    except (ValueError, RuntimeError) as error:
        return str(error)
    return ""


def evaluated(scene: bpy.types.Scene) -> str:
    """Digest of everything the frame shows: bones, every visible mesh with its materials, mask and overlay state."""
    graph, digest = bpy.context.evaluated_depsgraph_get(), hashlib.sha256()
    for bone in armature(scene).evaluated_get(graph).pose.bones:
        digest.update(np.array(bone.matrix).tobytes())
    for obj in sorted(scene.objects, key=lambda o: o.name):
        if obj.type != "MESH" or obj.hide_viewport:
            continue
        evaluated_object = obj.evaluated_get(graph)
        mesh = evaluated_object.to_mesh()
        points = np.zeros(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", points)
        digest.update(points.tobytes() + repr((obj.name.split(".")[0], [m and m.name for m in obj.data.materials], len(mesh.polygons))).encode())
        evaluated_object.to_mesh_clear()
    run = playback.current(scene)
    digest.update(json.dumps([run.colliders, run.provenance.get("diagnostics")], sort_keys=True).encode())
    return digest.hexdigest()[:12]


def at(scene: bpy.types.Scene, frame: int) -> str:
    scene.frame_set(frame)
    return evaluated(scene)


def counts() -> tuple[int, ...]:
    handlers = bpy.app.handlers
    return (len(bpy.data.objects), len(bpy.data.meshes), len(handlers.frame_change_pre), len(handlers.frame_change_post),
            len(handlers.load_pre), len(handlers.load_post), len(bpy.data.cameras))


def camera_matrix(scene: bpy.types.Scene) -> np.ndarray:
    return np.array(scene.camera.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world)


def finish_measuring() -> None:
    while measuring._job is not None:
        measuring.collect()
        time.sleep(0.05)


scene = bpy.context.scene
notes = Path(tempfile.mkdtemp()) / "notes.json"
bookmarks.path = lambda _scene: notes
a, b = scene.xpbd_slot_a, scene.xpbd_slot_b

# ---- Opening
check("A plays first", scene[playback.ACTIVE] == a and playback.current(scene).garment is None)
check("simulated and review are told apart", playback.source(scene).coverage == Frames(4590, 4850) and playback.review(scene) == REVIEW,
      f"{playback.source(scene).coverage}, {playback.review(scene)}")
check("30 fps", scene.render.fps == 30 and scene.render.fps_base == 1)
check("Solid loads no Luminous", "luminous_studio" not in sys.modules and not hasattr(bpy.types.Scene, "luminous"))
check("the full shot is the default", camera.shot(scene) == DEFAULT_SHOT and scene.camera.name == camera.NAME)

# ---- Frames: any order gives the same picture
overlays.show_guides(scene, playback.current(scene), True)
overlays.show_proxies(scene, playback.current(scene), True)
first = {frame: at(scene, frame) for frame in (4590, 4650, 4744, 4817, 4850)}
check("scrubbing backwards repeats every frame", all(at(scene, f) == first[f] for f in reversed(first)))
check("frames differ from each other", len(set(first.values())) == len(first))

# ---- A and B
camera.set_shot(scene, Camera.track(YYBBone.LEFT_THIGH, View.LEFT, 0.9, (0, 0, -0.2)))
scene.frame_set(4817)
view_before = camera_matrix(scene)
before_switching = counts()
panel.show(scene, Path(b))
b_state = evaluated(scene)
check("B shows its garment in place of the skinned one", playback.current(scene).garment is not None and b_state != first[4817])
check("frame, review range and shot stay", scene.frame_current == 4817 and playback.review(scene) == REVIEW
      and camera.shot(scene) == Camera.track(YYBBone.LEFT_THIGH, View.LEFT, 0.9, (0, 0, -0.2)) and np.array_equal(camera_matrix(scene), view_before))
panel.show(scene, Path(a))
check("A, B, A restores A", evaluated(scene) == first[4817])
for _ in range(6):
    panel.show(scene, Path(b))
    same_b = evaluated(scene) == b_state
    panel.show(scene, Path(a))
check("repeated switching restores both", same_b and evaluated(scene) == first[4817])
check("switching leaves no objects, meshes or handlers behind", counts() == before_switching, f"{before_switching} -> {counts()}")
overlays.clear()

# ---- Outside the run
panel.show(scene, Path(b))
b_state = evaluated(scene)
scene.frame_set(4900)
outside = evaluated(scene)
scene.frame_set(4901)
check("outside the run nothing is frozen or repeated", outside != evaluated(scene) and bpy.data.objects[garment_playback.OBJECT].hide_render
      and not garment_playback.body_object(scene).modifiers[garment_playback.MASK].show_viewport)
check("and it is said", "no physics here" in drawing.legend(scene)[0][1], drawing.legend(scene)[0][1])
check("jumping there is refused", "covers 4590-4850" in refused(playback.go_to, scene, 4900) and scene.frame_current == 4901)
scene.frame_set(4817)
check("coming back restores the garment", evaluated(scene) == b_state)

# ---- Muting looks, baking changes
playback.mute(scene, "garment", True)
muted = evaluated(scene)
playback.mute(scene, "garment", False)
check("muting the garment is undone exactly", muted != b_state and evaluated(scene) == b_state)
check("muting leaves settings and run alone", panel.edited(scene) is not None and scene[playback.ACTIVE] == b and baking.JOB.process is None)

# ---- The character's path does not depend on what looks at it
root = next(o for o in scene.objects if o.mmd_type == "ROOT")


def path_of_character() -> bytes:
    frames = []
    for frame in (4650, 4744, 4850):
        scene.frame_set(frame)
        frames.append(np.array(armature(scene).matrix_world @ camera.bone(scene, "センター").head))
    return np.array(frames + [np.array(root.location)]).tobytes()


before = path_of_character()
playback.set_review(scene, Frames(4700, 4720))
camera.set_shot(scene, GROUND_SHOT)
shot = camera_matrix(scene)
ground.show(scene, True)
check("the floor leaves the camera alone", ground.shown() and np.array_equal(camera_matrix(scene), shot))
ground.show(scene, False)
playback.set_review(scene, REVIEW)
check("range, floor and camera leave the character's path alone", path_of_character() == before)

# ---- Tracking
for name in ("左足", "頭", "センター"):
    camera.set_shot(scene, Camera.track(name, height=0.8, offset=(0.05, 0.0, -0.1)))
    scene.frame_set(4817)
    direct = camera_matrix(scene)
    for frame in range(4790, 4818):
        scene.frame_set(frame)
    forward = camera_matrix(scene)
    for frame in range(4840, 4816, -1):
        scene.frame_set(frame)
    target = armature(scene).evaluated_get(bpy.context.evaluated_depsgraph_get())
    head = np.array(target.matrix_world @ target.pose.bones[camera.bone(scene, name).name].head)
    expected = head + (0.05, -camera.DISTANCE, -0.1)
    check(f"tracking {name} gives one picture however the frame is reached",
          np.array_equal(direct, forward) and np.array_equal(direct, camera_matrix(scene)) and np.abs(direct[:3, 3] - expected).max() < 1e-5,
          f"{1000 * np.abs(direct[:3, 3] - expected).max():.4f} mm from the bone's offset")
check("a missing bone is named", "左足" in refused(camera.set_shot, scene, Camera.track("左脚足")) and camera.shot(scene).bone == "センター",
      refused(camera.set_shot, scene, Camera.track("左脚足")))
own = bpy.data.objects.new("My Camera", bpy.data.cameras.new("My Camera"))
scene.collection.objects.link(own)
scene.camera, own.location = own, (1, 2, 3)
camera.set_default_shot(scene)
check("a camera made by the user stays active and in place", scene.camera == own and tuple(own.location) == (1, 2, 3))
camera.set_shot(scene, DEFAULT_SHOT)
bpy.data.objects.remove(own)

# ---- Bookmarks
markers = [scene.timeline_markers.new("mine", frame=4700)]
scene.frame_set(4817)
camera.set_shot(scene, Camera.track(YYBBone.LEFT_THIGH, View.LEFT, 0.9))
bookmarks.load(scene, (Bookmark(167, "Intro"), Bookmark(4744, "Hair near arm")))
bookmarks.add(scene, "腿 and skirt", with_shot=True)
check("saved and supplied bookmarks share the list", [i.frame for i in scene.lms_bookmarks] == [167, 4744, 4817])
scene.lms_bookmarks[2].name = "Thigh"
camera.set_shot(scene, DEFAULT_SHOT)
scene.frame_set(4700)
bookmarks.jump(scene, scene.lms_bookmarks[2])
check("jumping restores frame and shot", scene.frame_current == 4817 and camera.shot(scene) == Camera.track(YYBBone.LEFT_THIGH, View.LEFT, 0.9))
check("a bookmark outside the run is refused", "covers" in refused(bookmarks.jump, scene, scene.lms_bookmarks[0]) and scene.frame_current == 4817)
bookmarks.load(scene, ())
check("only saved bookmarks return, renamed", [(i.frame, i.name) for i in scene.lms_bookmarks] == [(4817, "Thigh")])
bookmarks.save_shot(scene)
camera.set_shot(scene, DEFAULT_SHOT)
bookmarks.restore_shot(scene)
check("the saved shot returns", camera.shot(scene).bone == "左足")
bookmarks.remove(scene, 4817, "Thigh")
check("removed", len(scene.lms_bookmarks) == 0 and [m.name for m in scene.timeline_markers] == ["mine"])
scene.timeline_markers.remove(markers[0])

# ---- Measurements
scene.lms_show_crossings = scene.lms_show_strain = True
check("before measuring there is no number", measuring.measurement(scene) is None and "Waiting" in measuring.status(scene))
measuring.measure(scene)
running = measuring.status(scene)
scene.frame_set(4744)
check("another frame never shows it", measuring.measurement(scene) is None)
finish_measuring()
check("not even when it ends late", measuring.measurement(scene) is None)
scene.frame_set(4817)
found = measuring.measurement(scene)
check("back on its frame it is there", found is not None and not found.unavailable, f"was {running}")
n = {name: len(segments) for name, segments in found.segments.items()}
check("the legend counts what is drawn", f"{n['cloth_crossing']} garment edges through a thigh" in [t for _, t in drawing.legend(scene)], n)
garment = bpy.data.objects[garment_playback.OBJECT]
drawn = np.array([v.co[:] for v in garment.data.vertices])
ends = found.segments["cloth_crossing"].reshape(-1, 3)
distance = np.sqrt(((ends[:, None] - drawn[None]) ** 2).sum(-1)).min(1).max() if len(ends) else 0
check("crossing edges end on vertices of the garment shown", distance < 1e-6, f"{1000 * distance:.5f} mm")
body = garment_playback.body_object(scene).evaluated_get(bpy.context.evaluated_depsgraph_get())
mesh = body.to_mesh()
skin = np.array([v.co[:] for v in mesh.vertices])
body.to_mesh_clear()
ends = found.segments["thigh_crossing"].reshape(-1, 3)
distance = np.sqrt(((ends[:, None] - skin[None]) ** 2).sum(-1)).min(1).max()
check("thigh edges end on vertices of the skin Blender shows", distance < 2e-5, f"{1000 * distance:.4f} mm")
panel.show(scene, Path(a))
check("the lattice run says why not", "bones, not as a mesh" in measuring.status(scene) and measuring.measurement(scene) is None,
      measuring.status(scene))
measuring.measure(scene)
check("and starts nothing", measuring._job is None)
objects = len(bpy.data.objects)
scene.lms_show_crossings = scene.lms_show_strain = False
check("overlays are no objects", len(bpy.data.objects) == objects)

# ---- What must not be attached
scene.frame_set(4817)
state = evaluated(scene)
with tempfile.TemporaryDirectory() as folder:
    with np.load(b) as archive:
        arrays = {name: archive[name] for name in archive.files}
    broken = Path(folder) / "broken.npz"
    cases = {"a gap in the frames": arrays | {"frames": np.delete(arrays["frames"], 5)}, "no garment positions": {k: v for k, v in arrays.items() if k != "garment_origin"},
             "values that are not numbers": arrays | {"q": np.where(np.arange(arrays["q"].size).reshape(arrays["q"].shape) == 9, np.nan, arrays["q"])},
             "other bones": arrays | {"bones": np.array([f"x{n}" for n in arrays["bones"]])},
             "another scale": arrays | {"garment_world": np.diag([2.0, 2, 2, 1])},
             "other motion": arrays | {"provenance": np.array(json.dumps({"record": {"inputs": "0" * 64}, "inputs": "/nowhere.npz"}))}}
    for name, content in cases.items():
        np.savez(broken, **content)
        runs.keep_only({a, b})
        reason = refused(panel.show, scene, broken)
        check(f"refused: {name}", bool(reason) and scene[playback.ACTIVE] == a and evaluated(scene) == state, reason)
    broken.write_bytes(b"not a run")
    check("refused: a damaged file", bool(refused(panel.show, scene, broken)) and evaluated(scene) == state)
    np.savez(broken, **{k: v for k, v in arrays.items() if k != "provenance"})
    runs.keep_only({a, b})
    panel.show(scene, broken)
    check("an older run plays and says what it cannot prove", "does not name" in playback.current(scene).unverified)
    panel.show(scene, Path(a))
check("the good run still plays", evaluated(scene) == state)

# ---- Jobs and files
scene.xpbd_physics.compensate, scene.xpbd_physics.settle, scene.xpbd_physics.hair = 0, 2, False
scene.xpbd_bake_start, scene.xpbd_bake_end, scene.xpbd_bake_warmup = 4700, 4706, 4
bpy.ops.xpbd.bake(span="window")
scene.xpbd_physics.skirt_drag = 7.0
while baking.poll() is not None:
    time.sleep(0.2)
check("a narrow bake is shown", playback.current(scene).frames == Frames(4696, 4706), baking.JOB.error)
check("edits made meanwhile stay pending", panel.edited(scene).garment.drag == 7.0 and panel.loaded(scene).garment.drag != 7.0)
panel.show(scene, Path(b))
scene.frame_set(4850)
check("a wider run shows its later frames", playback.current(scene).position(4850) is not None
      and not bpy.data.objects[garment_playback.OBJECT].hide_render)

scene.render.resolution_percentage = 25
camera.set_shot(scene, Camera.track("左足", height=0.9))
scene.frame_set(4817)


def f12(name: str) -> np.ndarray:
    scene.render.filepath = str(notes.parent / name)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(notes.parent / name) + ".png")
    pixels = np.array(image.pixels[:])
    bpy.data.images.remove(image)
    return pixels


scene.render.image_settings.file_format = "PNG"
plain = f12("plain")
overlays.show_guides(scene, playback.current(scene), True)
overlays.show_proxies(scene, playback.current(scene), True)
scene.lms_show_crossings = scene.lms_show_strain = True
check("F12 ignores guides, proxies and measurements", np.array_equal(plain, f12("debug")) and plain.std() > 0.01)
camera.set_shot(scene, DEFAULT_SHOT)
check("F12 renders the shot", not np.array_equal(plain, f12("default")))

saved, handlers = notes.parent / "session.blend", counts()[2:6]
scene.frame_set(4817)
state = evaluated(scene)
bpy.ops.wm.save_as_mainfile(filepath=str(saved))
bpy.ops.xpbd.bake(span="window")
process = baking.JOB.process
session.register()
bpy.ops.wm.open_mainfile(filepath=str(saved))
scene = bpy.context.scene
process.wait()
check("opening a file ends the old bake and adds no handlers", baking.JOB.process is None and process.returncode != 0 and counts()[2:6] == handlers)
check("a saved session plays its run again", playback.current(scene).path == Path(b) and scene.frame_current == 4817 and evaluated(scene) == state)
bpy.ops.wm.read_homefile(use_empty=True)
check("another file has no Eval state", playback.current(bpy.context.scene) is None and not workbench.LMS_PT_scene.poll(bpy.context))
bpy.context.scene.frame_set(5)

print("eval check:", "FAILED " + ", ".join(FAILED) if FAILED else "all passed")
sys.exit(1 if FAILED else 0)
