"""GUI smoke test of the physics panel in a real Blender window (opens and closes Blender).

    uv run python -m tests.blender window

Runs after lms.blender.eval with a window: opens the sidebar on the Eval tab with every physics panel
expanded and forces real window redraws (a panel that is not drawn or raises fails), edits a setting, runs a short real bake through the
GUI timer, switches A/B, scrubs, renders one F12 frame, then quits. Results go to stdout and
build/logs/window-check.log. It cannot judge interactive feel or frame rate.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any

import bpy

from lms.blender.ui import panel, workbench
from lms.blender.workers import baking
from lms.workspace.paths import BUILD

LOG = BUILD / "logs" / "window-check.log"
RESULTS: list[str] = []
DRAW_ERRORS: list[str] = []
STATE: dict[str, Any] = {"step": 0, "t": time.time()}


def note(name: str, ok: bool, detail: str = "") -> None:
    line = f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}"
    print(line, flush=True)
    RESULTS.append(line)


def window_context() -> dict[str, Any]:
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    return dict(window=window, area=area, region=region)


def redraw() -> None:
    with bpy.context.temp_override(**window_context()):
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)


def wrapped(original: Any, name: str) -> Any:
    def draw(self: Any, context: bpy.types.Context) -> None:  # Blender requires exactly (self, context)
        STATE.setdefault("drawn", set()).add(name)
        try:
            original(self, context)
        except Exception:  # noqa: BLE001 - the test records any draw failure
            DRAW_ERRORS.append(f"{name}: {traceback.format_exc().splitlines()[-1]}")

    return draw


def eval_panels() -> list[type]:
    return [c for c in (*workbench.CLASSES, *panel.CLASSES) if issubclass(c, bpy.types.Panel)]


def expand_panels() -> None:
    """Re-register the Eval panels open (they start collapsed), each draw() wrapped to record errors."""
    panels = eval_panels()
    for cls in reversed(panels):
        bpy.utils.unregister_class(cls)
    ctx = window_context()
    ctx["area"].spaces[0].show_region_ui = True
    redraw()
    sidebar = next(r for r in ctx["area"].regions if r.type == "UI")
    # The sidebar's tab cannot be set from Python (read-only at runtime): show the panels in the
    # tab that is active, so they are actually drawn. In use they live under "Eval".
    category = sidebar.active_panel_category or "Eval"
    STATE["category"] = category
    for cls in panels:
        cls.draw = wrapped(cls.draw, cls.__name__)
        cls.bl_category = category
        cls.bl_options = set()
        bpy.utils.register_class(cls)


def draw_all() -> None:
    """Force real window redraws of the sidebar with every physics panel open."""
    STATE["drawn"] = set()
    redraw()
    redraw()
    panels = {c.__name__ for c in eval_panels()}
    missing = panels - STATE["drawn"]
    if missing:
        DRAW_ERRORS.append(f"not drawn: {sorted(missing)}")


def step() -> float | None:
    scene = bpy.context.scene
    s = STATE["step"]
    try:
        if s == 0:
            expand_panels()
            draw_all()
            note("all Eval panels draw (loaded state)", not DRAW_ERRORS,
                 "; ".join(DRAW_ERRORS) or f"{len(STATE['drawn'])} panels in tab {STATE['category']!r}")
            scene.xpbd_physics.skirt_shape = 120.0
            scene.xpbd_show_advanced = True
            DRAW_ERRORS.clear()
            draw_all()
            note("panels draw with a pending edit and advanced fields", not DRAW_ERRORS, "; ".join(DRAW_ERRORS))
            bpy.ops.xpbd.revert()
            bpy.ops.xpbd.slot(action="save_a")
            scene.xpbd_physics.compensate = 0
            scene.xpbd_physics.settle = 2
            scene.xpbd_physics.hair = False
            scene.xpbd_physics.skirt_shape = 20.0
            scene.xpbd_bake_start, scene.xpbd_bake_end, scene.xpbd_bake_warmup = 2590, 2610, 10
            STATE["before"] = scene["xpbd_cache_abs"]
            bpy.ops.xpbd.bake(span="window")
            STATE["t"] = time.time()
            STATE["step"] = 1
            return 0.5
        if s == 1:
            # The panel's own timer (panel._poll) attaches the result; draw the progress meanwhile.
            DRAW_ERRORS.clear()
            draw_all()
            if DRAW_ERRORS:
                note("panels draw during a bake", False, "; ".join(DRAW_ERRORS))
            running = baking.JOB.process is not None
            if running and time.time() - STATE["t"] < 300:
                return 1.0
            new = scene["xpbd_cache_abs"]
            note("background bake through the GUI timer attaches its cache", new != STATE["before"],
                 baking.JOB.error or Path(new).name)
            bpy.ops.xpbd.slot(action="save_b")
            for f in (2590, 2595, 2600, 2605, 2610, 2600):
                scene.frame_set(f)
                redraw()
            note("scrub the new cache with redraws", True, f"frame {scene.frame_current}")
            bpy.ops.xpbd.slot(action="show_a")
            redraw()
            ok_a = scene["xpbd_cache_abs"] == STATE["before"]
            bpy.ops.xpbd.slot(action="show_b")
            redraw()
            note("A/B switch in the window", ok_a and scene["xpbd_cache_abs"] == new)
            DRAW_ERRORS.clear()
            draw_all()
            note("panels draw after A/B (diff shown)", not DRAW_ERRORS, "; ".join(DRAW_ERRORS))
            STATE["step"] = 2
            return 0.5
        if s == 2:
            t = time.time()
            scene.render.resolution_percentage = 25
            result = bpy.ops.render.render(write_still=False)
            note("F12 render from the GUI session", "FINISHED" in result, f"{time.time() - t:.1f} s")
            shading = window_context()["area"].spaces[0].shading.type
            note("viewport shading", True, shading)
    except Exception:  # noqa: BLE001
        note(f"step {s}", False, traceback.format_exc().splitlines()[-1])
    LOG.write_text("\n".join(RESULTS) + "\n")
    failed = any(r.startswith("FAIL") for r in RESULTS)
    print("physics gui check:", "FAILED" if failed else "all passed", flush=True)
    bpy.ops.wm.quit_blender()
    return None


bpy.app.timers.register(step, first_interval=8.0)
