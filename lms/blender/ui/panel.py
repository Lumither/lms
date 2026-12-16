"""N > Eval > Physics and Comparison: edit the simulation settings, bake in the background, compare runs A and B.

The settings are those of lms.physics, one property each in display units.
Presets are the same TOML files as on the command line.
A failed or cancelled bake leaves the shown run untouched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import bpy
from bpy_extras.io_utils import ExportHelper, ImportHelper

from lms.blender.playing import playback, runs, scene_store
from lms.blender.ui.property_values import from_ui, precision, to_ui
from lms.blender.workers import baking
from lms.configuration import ConfigError
from lms.frames import Frames
from lms.physics import ContinueFrom, Physics, PlaceOnFirstPose, RampFromBindPose, files
from lms.physics.cloth import MeshGarment
from lms.physics.composition import SCHEMA
from lms.physics.parameters import from_stored
from lms.physics.presets import BUILT_IN
from lms.physics.schema import Field
from lms.preparation.clip_files import ClipFiles
from lms.workspace.files import publish_text

SECTIONS = (
    ("solver", "Solver"), ("contact", "Contact"), ("skirt", "Skirt"), ("panels", "Outer Panels"), ("tie", "Tie"),
    ("hair", "Hair"), ("hair.rod", "Hair Rods"), ("hair.contact", "Hair Contact"), ("hair.shape", "Hair Shape Model"),
    ("garment", "Garment (Mesh Cloth)"), ("garment.skirt", "Garment Skirt"), ("garment.overlay", "Garment Overlay"),
)


def _label(f: Field) -> str:
    name = f.key.rpartition(".")[2].replace("_", " ").title()
    unit = f.about.shown_unit or f.about.unit
    return f"{name} ({unit})" if unit else name


def _property(f: Field) -> Any:
    about = f.about
    described = dict(name=_label(f), description=f"{f.doc}. [{f.key}]" + ("  Rebuilds the guides." if about.rebuilds_guides else ""))
    if about.choices:
        return bpy.props.EnumProperty(items=[(c, c.title(), "") for c in about.choices], default=f.default, **described)
    if about.kind is str:
        return bpy.props.StringProperty(default=f.default, **described)
    if about.kind is bool:
        return bpy.props.BoolProperty(default=f.default, **described)
    if about.kind is int:
        return bpy.props.IntProperty(default=f.default, min=int(about.low or 0), max=int(about.high or 2**30), **described)
    return bpy.props.FloatProperty(default=f.default * about.scale, min=(about.low or 0.0) * about.scale, max=(about.high or 1e30) * about.scale,
                                   precision=precision(f), step=10, **described)


Settings = type("XPBD_PhysicsSettings", (bpy.types.PropertyGroup,),
                {"__annotations__": {f.name: _property(f) for f in SCHEMA.fields}})


def edited(scene: bpy.types.Scene) -> Physics:
    """The settings as edited now. Raises ConfigError while the chosen models cannot work together."""
    return from_ui({f.name: getattr(scene.xpbd_physics, f.name) for f in SCHEMA.fields})


def set_edited(scene: bpy.types.Scene, physics: Physics) -> None:
    for name, value in to_ui(physics).items():
        setattr(scene.xpbd_physics, name, value)


def loaded(scene: bpy.types.Scene) -> Physics | None:
    """The settings of the simulation the scene plays now."""
    run = playback.current(scene)
    if run is not None:
        return run.physics
    stored = scene_store.stored(scene) if scene.get(playback.SOURCE) == "keyed" else None
    return from_stored(stored["params"]) if stored else None


def pending_edits(scene: bpy.types.Scene) -> list[str]:
    """What baking would change about the shown simulation, or the one reason why it cannot be baked."""
    base = loaded(scene)
    try:
        return SCHEMA.difference(base, edited(scene)) if base is not None else []
    except ConfigError as error:
        return [str(error)]


def recordings(scene: bpy.types.Scene) -> tuple[Path, Path]:
    """Rig and surface recordings the scene bakes from: those chosen by hand, else the current ones of its clip.
    Raises FileNotFoundError if the clip is not prepared."""
    if scene.xpbd_inputs and scene.xpbd_surface:
        return Path(scene.xpbd_inputs), Path(scene.xpbd_surface)
    clip = scene_store.clip(scene)
    recorded = ClipFiles(clip.character, clip.motion).recording()
    assert recorded.surface is not None
    return Path(scene.xpbd_inputs or recorded.rig_motion), Path(scene.xpbd_surface or recorded.surface)


def show(scene: bpy.types.Scene, cache: Path, preview: Frames | None = None, expected: Frames | None = None) -> None:
    """Play a run in this scene, see playback.attach."""
    playback.attach(scene, cache, recordings(scene)[0], preview, expected)


_presets: dict[str, Physics] = {}  # read once at registration, so that drawing reads no file
_preset_items: list[tuple[str, str, str]] = []  # Blender keeps only references to a menu's strings


def matching_preset(physics: Physics) -> str | None:
    """The preset with exactly these settings, however they came about."""
    return next((name for name, settings in _presets.items() if settings == physics), None)


def settling(physics: Physics) -> str:
    """The synthetic steps before the first simulated frame, which no frame of the motion corresponds to."""
    match physics.solver.start:
        case ContinueFrom():
            return "continues a saved state"
        case RampFromBindPose(frames=ramp):
            return f"+ {physics.solver.settle + ramp} settling steps"
        case PlaceOnFirstPose():
            return f"+ {physics.solver.settle} settling steps"


def start_bake(scene: bpy.types.Scene, frames: Frames, preview: Frames | None = None) -> None:
    """Bake the edited settings over `frames` and show the result on `preview`.
    Edits made while it runs stay pending. The result of a bake for a closed scene is not shown."""
    physics, base = edited(scene), loaded(scene)
    record, shown = SCHEMA.to_record(physics), SCHEMA.to_record(base) if base is not None else {}
    sources = {name: "loaded simulation" if record[name] == shown.get(name) else "Blender" for name in SCHEMA.read(physics)}

    name = scene.name

    def show_result(cache: Path) -> None:
        asked = bpy.data.scenes[name]
        show(asked, cache, preview=preview, expected=frames)
        if preview is not None:
            asked.xpbd_bake_start, asked.xpbd_bake_end = preview.first, preview.last

    baking.start(physics, sources, *recordings(scene), (frames.first, frames.last),
                 (preview.first, preview.last) if preview else None, show_result)


# ---------------------------------------------------------------------------
# Operators


class XPBD_OT_preset(bpy.types.Operator):
    """Load a physics preset into the edited settings (does not simulate)"""

    bl_idname = "xpbd.load_preset"
    bl_label = "Load Preset"
    name: bpy.props.StringProperty()

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            set_edited(context.scene, files.load(self.name or context.scene.xpbd_preset))
        except ConfigError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class XPBD_OT_revert(bpy.types.Operator):
    """Set the edited settings back to those of the simulation shown now"""

    bl_idname = "xpbd.revert"
    bl_label = "Revert to Loaded"

    def execute(self, context: bpy.types.Context) -> set[str]:
        p = loaded(context.scene)
        if p is not None:
            set_edited(context.scene, p)
        return {"FINISHED"}


class XPBD_OT_import(bpy.types.Operator, ImportHelper):
    """Read a physics TOML file into the edited settings"""

    bl_idname = "xpbd.import_toml"
    bl_label = "Import TOML"
    filename_ext = ".toml"
    filter_glob: bpy.props.StringProperty(default="*.toml", options={"HIDDEN"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            set_edited(context.scene, files.load(Path(self.filepath)))
        except ConfigError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class XPBD_OT_export(bpy.types.Operator, ExportHelper):
    """Write the edited settings as a complete physics TOML preset"""

    bl_idname = "xpbd.export_toml"
    bl_label = "Export TOML"
    filename_ext = ".toml"
    filter_glob: bpy.props.StringProperty(default="*.toml", options={"HIDDEN"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            physics = edited(context.scene)
        except ConfigError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        publish_text(Path(self.filepath), files.to_toml(physics, f"Exported from Blender ({Path(bpy.data.filepath).name})"))
        self.report({"INFO"}, f"Wrote {self.filepath}")
        return {"FINISHED"}


class XPBD_OT_bake(bpy.types.Operator):
    """Simulate with the edited settings in the background; the result replaces the shown simulation when complete"""

    bl_idname = "xpbd.bake"
    bl_label = "Bake"
    span: bpy.props.EnumProperty(items=[("current", "Timeline", ""), ("window", "Window", ""), ("full", "Full Motion", "")])

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        clip = scene_store.clip(scene).frames
        preview = None
        if self.span == "full":
            frames = clip
        else:
            timeline = playback.review(scene)
            start, end = (timeline.first, timeline.last) if self.span == "current" else (scene.xpbd_bake_start, scene.xpbd_bake_end)
            if start < clip.first or end > clip.last or end <= start:
                self.report({"ERROR"}, f"Choose a window within {clip} with End after Start")
                return {"CANCELLED"}
            preview, frames = Frames(start, end), Frames(max(clip.first, start - scene.xpbd_bake_warmup), end)
        try:
            start_bake(scene, frames, preview)
        except (OSError, RuntimeError, ConfigError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Baking frames {frames} in the background")
        return {"FINISHED"}


class XPBD_OT_cancel(bpy.types.Operator):
    """Stop the running bake; the shown simulation stays"""

    bl_idname = "xpbd.cancel"
    bl_label = "Cancel Bake"

    def execute(self, context: bpy.types.Context) -> set[str]:
        baking.cancel()
        return {"FINISHED"}


class XPBD_OT_slot(bpy.types.Operator):
    """Save the shown simulation in slot A or B, or show the simulation in a slot"""

    bl_idname = "xpbd.slot"
    bl_label = "Simulation Slot"
    action: bpy.props.EnumProperty(items=[("save_a", "Save A", ""), ("save_b", "Save B", ""), ("show_a", "Show A", ""),
                                          ("show_b", "Show B", ""), ("previous", "Restore Previous", "")])

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        current = scene.get(playback.ACTIVE, "")
        if self.action.startswith("save"):
            if not current:
                self.report({"ERROR"}, "No cached simulation is shown")
                return {"CANCELLED"}
            setattr(scene, f"xpbd_slot_{self.action[-1]}", current)
            return {"FINISHED"}
        target = scene.xpbd_previous if self.action == "previous" else getattr(scene, f"xpbd_slot_{self.action[-1]}")
        if not target:
            self.report({"ERROR"}, "That slot is empty")
            return {"CANCELLED"}
        try:
            show(scene, Path(target))
        except (OSError, ValueError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Panels


class XPBD_PT_physics(bpy.types.Panel):
    bl_idname = "XPBD_PT_physics"
    bl_label = "Physics"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Eval"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 3

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.scene.get(playback.SOURCE) in ("run", "keyed")

    def draw(self, context: bpy.types.Context) -> None:
        layout, scene = self.layout, context.scene
        row = layout.row(align=True)
        row.prop(scene, "xpbd_preset", text="")
        row.operator("xpbd.load_preset", text="Load Settings").name = ""
        row = layout.row(align=True)
        row.operator("xpbd.import_toml", icon="IMPORT")
        row.operator("xpbd.export_toml", icon="EXPORT")
        layout.prop(scene, "xpbd_show_advanced")
        base = loaded(scene)
        try:
            edited(scene)
        except ConfigError as e:
            layout.label(text=str(e), icon="ERROR")
            return
        changes = pending_edits(scene)
        box = layout.box()
        if base is not None:
            active = matching_preset(base) or "Custom"
            box.label(text=f"Playing  {active}", icon="FILE_CACHE")
            if base.garment is not None:
                box.label(text=f"Skirt  {type(base.garment).__name__}, {settling(base)}")
            if isinstance(base.garment, MeshGarment):
                box.label(text=f"Garment contact  {type(base.garment.body_contact).__name__ if base.garment.body_contact else 'none'}")
            if active == "m08-quality":
                box.label(text="Unstable cloth preset", icon="ERROR")
        if changes:
            box.label(text=f"Bake to apply edits ({len(changes)})", icon="ERROR")
            for c in changes[:8]:
                box.label(text=c.replace("garment.body_contact:", "Contact:"))
            box.operator("xpbd.revert", icon="LOOP_BACK")
        else:
            box.label(text="No pending edits", icon="CHECKMARK")
        box.prop(scene, "xpbd_overrides", text="Set")
        box.operator("lms.do", text="Apply to Edited Settings").operation = "apply_overrides"


def _section_panel(section: str, title: str) -> type:
    def draw(self: bpy.types.Panel, context: bpy.types.Context) -> None:
        scene = context.scene
        try:
            read = SCHEMA.read(edited(scene))
        except ConfigError:
            read = set(SCHEMA.by_name)
        col = self.layout.column(align=True)
        for f in SCHEMA.fields:
            if f.section != section or (f.about.advanced and not scene.xpbd_show_advanced):
                continue
            row = col.row(align=True)
            on = f.name in read
            row.active = on
            row.prop(scene.xpbd_physics, f.name, text=_label(f) + ("" if on else "  (inactive)"))

    return type(f"XPBD_PT_physics_{section.replace('.', '_')}", (bpy.types.Panel,), dict(
        bl_label=title, bl_space_type="VIEW_3D", bl_region_type="UI", bl_category="Eval", bl_parent_id="XPBD_PT_physics",
        bl_options={"DEFAULT_CLOSED"}, draw=draw))


class XPBD_PT_simulate(bpy.types.Panel):
    bl_label = "Simulation"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Eval"
    bl_parent_id = "XPBD_PT_physics"

    def draw(self, context: bpy.types.Context) -> None:
        layout, scene = self.layout, context.scene
        timeline, run = playback.review(scene), playback.current(scene)
        if run is not None:
            layout.label(text=f"Simulated   {run.frames}", icon="FILE_CACHE")
        job = baking.JOB
        if job.process is not None:
            if job.frames is not None:
                layout.label(text=f"Baking   {Frames(*job.frames)}")
            layout.progress(factor=job.progress, text=job.message)
            layout.operator("xpbd.cancel", icon="CANCEL")
        else:
            row = layout.row(align=True)
            row.prop(scene, "xpbd_bake_start", text="Start")
            row.prop(scene, "xpbd_bake_end", text="End")
            layout.prop(scene, "xpbd_bake_warmup", text="Warm-up")
            window = scene.xpbd_bake_start, scene.xpbd_bake_end
            layout.operator("xpbd.bake", text=f"Bake Window  {window[0]}-{window[1]}", icon="PLAY").span = "window"
            if window != (timeline.first, timeline.last):
                layout.operator("xpbd.bake", text=f"Bake Review Range  {timeline}", icon="FILE_REFRESH").span = "current"
            layout.operator("xpbd.bake", text="Bake Full Motion", icon="PLAY").span = "full"
        if job.error:
            for line in job.error.splitlines()[-3:]:
                layout.label(text=line, icon="ERROR")


class XPBD_PT_compare(bpy.types.Panel):
    bl_label = "Comparison"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Eval"
    bl_order = 5
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return playback.current(context.scene) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout, scene = self.layout, context.scene
        row = layout.row(align=True)
        row.operator("xpbd.slot", text="Save A").action = "save_a"
        row.operator("xpbd.slot", text="Save B").action = "save_b"
        row = layout.row(align=True)
        current = scene.get(playback.ACTIVE, "")
        row.operator("xpbd.slot", text="Show A", depress=bool(current) and current == scene.xpbd_slot_a).action = "show_a"
        row.operator("xpbd.slot", text="Show B", depress=bool(current) and current == scene.xpbd_slot_b).action = "show_b"
        layout.operator("xpbd.slot", text="Restore Previous", icon="LOOP_BACK").action = "previous"
        for slot in ("a", "b"):
            path = getattr(scene, f"xpbd_slot_{slot}")
            layout.label(text=f"{slot.upper()}: {Path(path).name if path else 'empty'}")
        a, b = runs.loaded(scene.xpbd_slot_a), runs.loaded(scene.xpbd_slot_b)
        if a is not None and b is not None:
            box = layout.box()
            box.label(text="A -> B")
            for line in SCHEMA.difference(a.physics, b.physics, units=True)[:10] or ["identical settings"]:
                box.label(text=line)
            if a.frames != b.frames:
                box.label(text=f"Simulated  {a.frames} and {b.frames}")


class XPBD_PT_diagnostics(bpy.types.Panel):
    bl_label = "Solver Diagnostics"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Eval"
    bl_parent_id = "LMS_PT_inspection"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        run = playback.current(context.scene)
        prov = run.provenance if run is not None else {}
        if not prov:
            self.layout.label(text="No diagnostics stored with this simulation")
            return
        col = self.layout.column(align=True)
        t = prov.get("timing", {})
        col.label(text=f"Solver {t.get('ms_median', '?')} ms/frame median, {t.get('simulate_s', '?')} s total")
        for k, v in prov.get("metrics", {}).items():
            col.label(text=f"{k.replace('_', ' ')}: {v}")
        for k in ("hair_stretch", "skirt_stretch", "panel_stretch", "tie_stretch"):
            s = prov.get("diagnostics", {}).get(k)
            if s:
                col.label(text=f"{k.replace('_', ' ')}: p99 {100 * s['p99']:.1f}%, max {100 * s['max']:.1f}%")


CLASSES = [Settings, XPBD_OT_preset, XPBD_OT_revert, XPBD_OT_import, XPBD_OT_export, XPBD_OT_bake, XPBD_OT_cancel,
           XPBD_OT_slot, XPBD_PT_physics, *[_section_panel(s, t) for s, t in SECTIONS], XPBD_PT_simulate,
           XPBD_PT_compare, XPBD_PT_diagnostics]


def register() -> None:
    _presets.clear()
    for name in files.names():
        try:
            _presets[name] = files.load(name)
        except ConfigError as error:
            print(f"preset    {name} is left out: {error}")
    _preset_items[:] = [(name, name, "Built in" if name in BUILT_IN else f"configs/physics/{name}.toml") for name in _presets]
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    S = bpy.types.Scene
    S.xpbd_physics = bpy.props.PointerProperty(type=Settings)
    S.xpbd_preset = bpy.props.EnumProperty(name="Preset", items=lambda self, context: _preset_items)
    S.xpbd_show_advanced = bpy.props.BoolProperty(name="Show Advanced Settings", default=False)
    S.xpbd_bake_start = bpy.props.IntProperty(name="Start", min=0)
    S.xpbd_bake_end = bpy.props.IntProperty(name="End", min=0)
    S.xpbd_bake_warmup = bpy.props.IntProperty(name="Warm-up", description="Frames simulated before Start", default=60, min=0)
    S.xpbd_inputs = bpy.props.StringProperty(name="Motion Inputs", subtype="FILE_PATH", description="Empty uses the clip's recording")
    S.xpbd_surface = bpy.props.StringProperty(name="Character Surface", subtype="FILE_PATH", description="Empty uses the clip's recording")
    S.xpbd_slot_a = bpy.props.StringProperty(name="Slot A")
    S.xpbd_slot_b = bpy.props.StringProperty(name="Slot B")
    S.xpbd_previous = bpy.props.StringProperty(name="Previous Simulation")


def sync(scene: bpy.types.Scene) -> None:
    """Initialize once after the launcher has selected the playback range."""
    p = loaded(scene)
    if p is not None:
        set_edited(scene, p)
        match = matching_preset(p)
        if match:
            scene.xpbd_preset = match
    reviewed, run = playback.review(scene), playback.current(scene)
    scene.xpbd_bake_start, scene.xpbd_bake_end = reviewed.first, reviewed.last
    if run is not None:
        scene.xpbd_bake_warmup = max(0, reviewed.first - run.frames.first)
