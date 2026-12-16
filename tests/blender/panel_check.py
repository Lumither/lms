"""Headless check of the Blender physics panel (registration, editing, presets, bake, A/B, failure).

    uv run python -m tests.blender panel

Runs after lms.blender.eval has opened the scene. What it cannot check: panel drawing and progress display
(they need a window), Rendered viewport, F12. Those need a person, or window_check.py.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np

from lms.blender.playing import bone_playback, playback
from lms.blender.ui import panel
from lms.blender.workers import baking
from lms.frames import Frames
from lms.physics import files
from lms.physics.composition import SCHEMA
from lms.workspace import machine

FAILED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")
    if not ok:
        FAILED.append(name)


def wait() -> None:
    """Drive the job's timer callback by hand, since timers do not run headless."""
    while baking.poll() is not None:
        time.sleep(0.5)


def pose(scene: bpy.types.Scene, frame: int) -> np.ndarray:
    """Bone tails of the skirt chains (chain roots are attached to the body; tails move with the cache)."""
    scene.frame_set(frame)
    arm = bone_playback.armature(scene)
    return np.array([list(b.tail) for b in arm.pose.bones if b.name.startswith("スカート")])


scene = bpy.context.scene
first = Path(scene["xpbd_cache_abs"])
loaded = panel.loaded(scene)
missing = [c.__name__ for c in panel.CLASSES if not c.is_registered]
check("panel classes registered", not missing, ", ".join(missing))
check("one property per field", all(hasattr(scene.xpbd_physics, f.name) for f in SCHEMA.fields))
check("edited settings start from the shown cache", panel.edited(scene) == loaded)
check("bake range starts from the playback loop",
      (scene.xpbd_bake_start, scene.xpbd_bake_end) == (scene.frame_preview_start, scene.frame_preview_end))
check("warm-up includes the actual cached history",
      scene.xpbd_bake_start - scene.xpbd_bake_warmup == playback.current(scene).frames.first)
check("shown cache equals the m07-fitted preset", loaded == files.load("m07-fitted"))
check("preset starts on the playing cache", scene.xpbd_preset == "bone-lattice")
scene.xpbd_preset = "m08-neural"
check("selection alone leaves playback and edits intact",
      panel.matching_preset(panel.loaded(scene)) == "bone-lattice" and panel.edited(scene) == loaded)
bpy.ops.xpbd.load_preset(name="")
neural = panel.edited(scene)
check("loading neural settings leaves playback intact",
      panel.matching_preset(neural) == "m08-neural" and panel.loaded(scene) == loaded)
check("bakes get a clean environment", not set(machine.BLENDER_ONLY).intersection(machine.worker_environment()))
check("Blender itself never loaded the simulation", not [m for m in sys.modules if m.startswith(("lms.physics.bones", "lms.physics.native")) or m == "torch"])
scene.xpbd_preset = "m07-fitted"
bpy.ops.xpbd.revert()

# Tiny compliance stays editable: 1e-7 is shown as 0.1 x 1e-6.
scene.xpbd_physics.skirt_column = 0.2
check("display scaling", panel.edited(scene).garment.column_compliance == 2e-7)
check("edits are pending, not simulated", SCHEMA.difference(loaded, panel.edited(scene)) == ["skirt.column_compliance: 1e-07 -> 2e-07"]
      and Path(scene["xpbd_cache_abs"]) == first)
bpy.ops.xpbd.revert()
check("revert", panel.edited(scene) == loaded)

bpy.ops.xpbd.load_preset(name="soft")
check("load preset", panel.edited(scene) == files.load("soft"))
with tempfile.TemporaryDirectory() as d:
    out = Path(d) / "edited.toml"
    bpy.ops.xpbd.export_toml(filepath=str(out))
    bpy.ops.xpbd.load_preset(name="m07-fitted")
    bpy.ops.xpbd.import_toml(filepath=str(out))
    check("export and import TOML", panel.edited(scene) == files.load("soft"))

scene.xpbd_overrides = "skirt.shape=77 panel_drag=bogus"
try:
    rejected = "CANCELLED" in bpy.ops.lms.do(operation="apply_overrides")
except RuntimeError as e:  # bpy.ops raises when the operator reports an error
    rejected = "expected a number" in str(e)
check("bad override rejected", rejected and panel.edited(scene).garment.shape == 60)
scene.xpbd_overrides = "skirt.shape=77"
bpy.ops.lms.do(operation="apply_overrides")
check("override applies to edited settings", panel.edited(scene).garment.shape == 77)

# A real background bake of a short window without rest compensation (seconds, not minutes).
bpy.ops.xpbd.load_preset(name="m07-fitted")
scene.xpbd_physics.compensate = 0
scene.xpbd_physics.settle = 2
scene.xpbd_physics.hair = False
# The preset's skirt is stiff (shape 400): compensation and history alone move it by ~0.02 degrees here.
scene.xpbd_physics.skirt_shape = 20
scene.xpbd_bake_start, scene.xpbd_bake_end, scene.xpbd_bake_warmup = 2590, 2600, 10
before = pose(scene, 2595)
bpy.ops.xpbd.slot(action="save_a")
bpy.ops.xpbd.bake(span="window")
wait()
new = Path(scene["xpbd_cache_abs"])
check("bake attaches a new cache", new != first and new.exists(), baking.JOB.error or new.name)
check("the reference cache is untouched", first.exists())
check("preview range follows the window", (scene.frame_preview_start, scene.frame_preview_end) == (2590, 2600))
after = pose(scene, 2595)
moved = float(np.abs(after - before).max())
check("new cache drives the bones", moved > 1e-3, f"max bone tail change {1000 * moved:.1f} mm")
check("edited settings match the new cache", panel.edited(scene) == panel.loaded(scene))

bpy.ops.xpbd.slot(action="save_b")
bpy.ops.xpbd.slot(action="show_a")
check("show A restores the reference", Path(scene["xpbd_cache_abs"]) == first and np.allclose(pose(scene, 2595), before))
bpy.ops.xpbd.slot(action="show_b")
check("show B", Path(scene["xpbd_cache_abs"]) == new and np.allclose(pose(scene, 2595), after))

# The same settings again reuse the cache instead of simulating.
bpy.ops.xpbd.bake(span="window")
wait()
check("identical bake reuses its cache", Path(scene["xpbd_cache_abs"]) == new)

# Extending the timeline past a short cache must simulate the extra frames, even
# when the editable Bake Window fields still describe the previous interval.
scene.frame_preview_end = 2605
scene.frame_set(2603)
check("extended timeline starts outside the old cache", playback.current(scene).position(2603) is None)
bpy.ops.xpbd.bake(span="current")
wait()
extended = Path(scene["xpbd_cache_abs"])
check("timeline bake extends through the last frame", extended != new and
      playback.current(scene).frames == Frames(2580, 2605), baking.JOB.error)
check("timeline bake updates the window fields", (scene.xpbd_bake_start, scene.xpbd_bake_end) == (2590, 2605))
try:
    panel.show(scene, new, expected=Frames(2580, 2605))
except ValueError as e:
    check("short result rejected before switching caches", "not the requested" in str(e)
          and Path(scene["xpbd_cache_abs"]) == extended)
else:
    check("short result rejected before switching caches", False)

# Cancel: the shown cache stays.
scene.xpbd_physics.skirt_drag = 2.5
scene.xpbd_bake_start, scene.xpbd_bake_end = 2000, 2400
bpy.ops.xpbd.bake(span="window")
time.sleep(3)
bpy.ops.xpbd.cancel()
wait()
check("cancel keeps the shown cache", Path(scene["xpbd_cache_abs"]) == extended and baking.JOB.error == "cancelled",
      baking.JOB.error)

# A failing bake (invalid settings reach the subprocess through a hand-edited file) keeps it too.
scene.xpbd_inputs = "/nonexistent/inputs.npz"
scene.xpbd_bake_start, scene.xpbd_bake_end = 2590, 2600
bpy.ops.xpbd.bake(span="window")
wait()
check("failed bake keeps the shown cache", Path(scene["xpbd_cache_abs"]) == extended and bool(baking.JOB.error))

print("physics ui check:", "FAILED " + ", ".join(FAILED) if FAILED else "all passed")
sys.exit(1 if FAILED else 0)
