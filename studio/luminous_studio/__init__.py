"""Blender front end for the local Luminous Studio renderer."""

bl_info = {
    "name": "Luminous Studio",
    "author": "Luminous Studio",
    "version": (0, 6, 0),
    "blender": (4, 3, 0),
    "location": "3D Viewport > Sidebar > Luminous",
    "description": "Render evaluated geometry with Luminous Torch",
    "category": "Render",
}

import json
import tempfile
import traceback
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, Panel, PropertyGroup, RenderEngine
from bpy_extras.io_utils import ExportHelper, ImportHelper

from . import bridge, viewport

ENGINE = "LUMINOUS_STUDIO"
PACKAGED = Path(__file__).with_name("runtime.json")  # only in an installed add-on
if TYPE_CHECKING or not PACKAGED.exists():
    from luminous import config as tuning
    from luminous import yyb
else:
    from . import settings as tuning
    from . import yyb


def runtime() -> tuple[dict[str, str], Path]:
    """The checkout and its interpreter, and a folder for jobs. Raises RuntimeError if either is gone."""
    if PACKAGED.exists():
        config = json.loads(PACKAGED.read_text())
    else:
        from lms.workspace.machine import REPOSITORY, project_python

        config = {"root": str(REPOSITORY), "python": str(project_python())}
    root = Path(config["root"])
    for path in (Path(config["python"]), root / "luminous" / "worker.py"):
        if not path.is_file():
            raise RuntimeError(f"Missing {path}. Run `uv run lms prepare` in the checkout"
                               + (", then `uv run lms package-addon` and install the new add-on" if PACKAGED.exists() else ""))
    out = root / "build" / "frames"
    out.mkdir(parents=True, exist_ok=True)
    return config, out


class LuminousOptions(PropertyGroup):
    device: EnumProperty(
        name="Shading",
        description="PyTorch shading and filtering device",
        items=[
            ("auto", "Auto", "Try CUDA, then MPS, then CPU"),
            ("cpu", "CPU", "Use the CPU for all stages"),
            ("mps", "Apple MPS", "Use Apple Metal for tensor operations"),
            ("cuda", "CUDA", "Use an NVIDIA GPU for tensor operations"),
        ],
        default="auto",
    )
    rays: EnumProperty(
        name="Ray Queries",
        description="Choose a ray intersection backend",
        items=[
            ("auto", "Auto", "Try Metal with MPS and fall back to Embree"),
            ("metal", "Metal", "Require Apple MPS and Metal ray tracing"),
            ("embree", "Embree CPU", "Force CPU ray queries"),
        ],
        default="auto",
    )
    viewport_samples: IntProperty(name="Viewport Samples", default=16, min=1, max=512)
    viewport_size: IntProperty(
        name="Viewport Long Edge", default=640, min=128, max=2048
    )
    viewport_motion: FloatProperty(
        name="Motion Scale",
        default=0.5,
        min=0.15,
        max=1,
        subtype="FACTOR",
        description="Preview resolution while navigating, limited to 384 pixels on the long edge",
    )
    viewport_threshold: FloatProperty(
        name="Noise Threshold",
        default=0.025,
        min=0,
        max=0.25,
        precision=3,
        description="Stop sampling stable pixels after four samples. Zero disables adaptive sampling",
    )
    viewport_temporal: BoolProperty(
        name="Temporal Reprojection",
        default=True,
        description="Reuse compatible camera history during navigation and the first refinement",
    )
    viewport_svgf: BoolProperty(
        name="Variance-Guided Filter",
        default=True,
        description="Use luminance variance to guide viewport denoising",
    )


def define_controls() -> None:
    """Keep RNA ranges, labels and defaults synchronized with the offline renderer."""
    for name, spec in tuning.CONTROLS.items():
        default = getattr(tuning.DEFAULT, name)
        if isinstance(default, tuple):
            prop = FloatVectorProperty(
                name=spec.label,
                description=spec.help,
                size=3,
                default=default,
                min=spec.low,
                max=spec.high,
                precision=3,
                subtype="XYZ" if spec.low < 0 else "COLOR",
            )
        elif isinstance(default, int):
            prop = IntProperty(
                name=spec.label,
                description=spec.help,
                default=default,
                min=int(spec.low),
                max=int(spec.high),
            )
        else:
            prop = FloatProperty(
                name=spec.label,
                description=spec.help,
                default=default,
                min=spec.low,
                max=spec.high,
                step=1,
                precision=3,
            )
        LuminousOptions.__annotations__[name] = prop


define_controls()


def snapshot(options: LuminousOptions) -> tuning.Settings:
    values: dict[str, tuning.Value] = {}
    for name, spec in tuning.CONTROLS.items():
        value = getattr(options, name)
        default = getattr(tuning.DEFAULT, name)
        if isinstance(default, tuple):
            x, y, z = value
            values[name] = (x, y, z)
        elif isinstance(default, int):
            values[name] = value
        else:
            # RNA float32 may represent an endpoint just outside the JSON range.
            values[name] = min(spec.high, max(spec.low, value))
    return tuning.Settings.parse({"version": 1, "settings": values})


def apply_settings(options: LuminousOptions, settings: tuning.Settings) -> None:
    for name in tuning.CONTROLS:
        setattr(options, name, getattr(settings, name))


class LUMINOUS_OT_preset(Operator):
    bl_idname = "luminous.preset"
    bl_label = "Apply Preset"
    bl_description = (
        "Replace the render settings, keeping the device, output size and scene camera"
    )
    bl_options: ClassVar[set[str]] = {"UNDO"}
    preset: EnumProperty(name="Preset", items=[(k, k, k) for k in tuning.PRESETS])

    def execute(self, context: bpy.types.Context) -> set[str]:
        apply_settings(context.scene.luminous, tuning.PRESETS[self.preset])
        return {"FINISHED"}


class LUMINOUS_OT_import_settings(Operator, ImportHelper):
    bl_idname = "luminous.import_settings"
    bl_label = "Import Settings"
    bl_options: ClassVar[set[str]] = {"UNDO"}
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            settings = tuning.Settings.load(Path(bpy.path.abspath(self.filepath)))
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        apply_settings(context.scene.luminous, settings)
        self.report({"INFO"}, "Settings imported")
        return {"FINISHED"}


class LUMINOUS_OT_export_settings(Operator, ExportHelper):
    bl_idname = "luminous.export_settings"
    bl_label = "Export Settings"
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            snapshot(context.scene.luminous).save(Path(bpy.path.abspath(self.filepath)))
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, "Settings saved")
        return {"FINISHED"}


def configure(scene: bpy.types.Scene) -> None:
    if not any(
        o.type == "MESH"
        and (bridge.part_index(o) is not None or bridge.slot_parts(o) is not None)
        for o in scene.objects
    ):
        raise ValueError("No mesh that Luminous knows; import the character first")
    camera = scene.camera
    if not camera or camera.data.type != "ORTHO":
        cameras = [
            o for o in scene.objects if o.type == "CAMERA" and o.data.type == "ORTHO"
        ]
        camera = next((o for o in cameras if o.name.startswith("Full")), None)
        if camera is None:
            camera = cameras[0] if cameras else None
    if camera is None:
        raise ValueError("Select an orthographic scene camera or import the character")
    scene.camera = camera
    r = scene.render
    r.engine = ENGINE
    r.resolution_x, r.resolution_y = 1200, 1800
    r.resolution_percentage = 40
    r.pixel_aspect_x = r.pixel_aspect_y = 1
    r.use_border = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1


HAIR_CARDS = [yyb.NAMES.index(name) for name in ("Hair01", "Hair02", "Hairshadow", "Hair03")]


def configure_hair_preview(scene: bpy.types.Scene) -> None:
    """Avoid sorting overlapping hair cards by draw order in Material Preview."""
    for obj in scene.objects:
        if obj.type != "MESH" or bridge.part_index(obj) not in HAIR_CARDS:
            continue
        material = obj.active_material
        if material and material.surface_render_method == "BLENDED":
            material.surface_render_method = "DITHERED"


class LUMINOUS_OT_import(Operator):
    bl_idname = "luminous.import_character"
    bl_label = "Import Character"
    bl_description = "Open the character in her bind pose in a new scene and keep your current scene intact"
    bl_options: ClassVar[set[str]] = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        original = context.window.scene
        try:
            path = bridge.character_asset(runtime()[0])
            scene = bpy.data.scenes.new("Luminous Character")
            context.window.scene = scene
            result = bpy.ops.import_scene.gltf(
                filepath=str(path), import_pack_images=True
            )
            if "FINISHED" not in result:
                raise RuntimeError("glTF import failed. Enable the glTF 2.0 importer.")
            configure_hair_preview(scene)
            configure(scene)
            for area in context.screen.areas if context.screen else ():
                if area.type == "VIEW_3D":
                    area.spaces.active.region_3d.view_perspective = "CAMERA"
            self.report({"INFO"}, "The character is ready. Press F12 to render.")
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001 - report errors at the Blender callback boundary
            context.window.scene = original
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class LUMINOUS_OT_current(Operator):
    bl_idname = "luminous.use_current"
    bl_label = "Use Current Scene"
    bl_description = "Use imported Luminous meshes, set Standard color management and 480 × 720 output"
    bl_options: ClassVar[set[str]] = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            runtime()
            configure(context.scene)
        except Exception as exc:  # noqa: BLE001 - report errors at the Blender callback boundary
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


CORNER_MAPS: dict[int, bridge.CornerMap] = {}


def evaluated_meshes(
    depsgraph: bpy.types.Depsgraph,
) -> Iterator[tuple[int, bridge.Mesh]]:
    for instance in depsgraph.object_instances:
        obj = instance.object
        if (
            obj.type != "MESH"
            or obj.hide_render
            or not getattr(instance, "show_self", True)
        ):
            continue
        part = bridge.part_index(obj)
        if part is None:
            slots = bridge.slot_parts(obj)
            if slots is not None:
                yield from bridge.extract_parts(
                    obj, instance.matrix_world, slots, CORNER_MAPS, obj.original.as_pointer()
                )
            continue
        mesh = bridge.extract(obj, instance.matrix_world, part)
        if mesh is not None:
            yield part, mesh


class LUMINOUS_RenderEngine(RenderEngine):
    bl_idname = ENGINE
    bl_label = "Luminous"
    bl_use_preview = False
    bl_use_eevee_viewport = True

    preview_state: viewport.Preview | None = None

    def __del__(self) -> None:
        if self.preview_state is not None:
            self.preview_state.stop()

    def view_update(
        self, context: bpy.types.Context, depsgraph: bpy.types.Depsgraph
    ) -> None:
        if self.preview_state is None:
            self.preview_state = viewport.Preview()
        self.preview_state.update(depsgraph)

    def view_draw(
        self, context: bpy.types.Context, depsgraph: bpy.types.Depsgraph
    ) -> None:
        scene = depsgraph.scene_eval
        options = scene.luminous
        if context.region_data.is_perspective:
            if self.preview_state is not None:
                self.preview_state.stop()
                self.preview_state = None
            self.update_stats(
                "Luminous", "Use an orthographic view for the preview"
            )
            return
        if self.preview_state is None:
            self.preview_state = viewport.Preview()
        state = self.preview_state
        try:
            config, out = runtime()
            job = viewport.projection(context, scene, options.viewport_size)
            settings = replace(snapshot(options), samples=options.viewport_samples)
            job.update(
                device=options.device,
                rays=options.rays,
                motion_scale=options.viewport_motion,
                threshold=options.viewport_threshold,
                temporal=options.viewport_temporal,
                svgf=options.viewport_svgf,
                config=settings.document(),
            )
            state.poll(job, config, out, evaluated_meshes(depsgraph))
            state.draw()
            if not state.done:
                state.wake(context.area)
        except Exception as exc:  # noqa: BLE001 - report errors at the Blender callback boundary
            state.stop()
            state.done = True
            state.status = (
                str(exc).strip().splitlines()[-1]
                if str(exc).strip()
                else "Preview failed"
            )
            traceback.print_exc()
        self.update_stats("Luminous", state.status)

    def update_render_passes(
        self, scene: bpy.types.Scene, render_layer: bpy.types.ViewLayer
    ) -> None:
        self.register_pass(scene, render_layer, "Combined", 4, "RGBA", "COLOR")
        for name in bridge.PASSES:
            self.register_pass(scene, render_layer, name, 4, "RGBA", "COLOR")

    def render(self, depsgraph: bpy.types.Depsgraph) -> None:
        try:
            self.render_scene(depsgraph)
        except Exception as exc:  # noqa: BLE001 - report errors at the Blender callback boundary
            traceback.print_exc()
            self.report({"ERROR"}, f"Luminous: {exc}")

    def render_scene(self, depsgraph: bpy.types.Depsgraph) -> None:
        config, out = runtime()
        scene = depsgraph.scene_eval
        camera = scene.camera
        if camera is None or camera.data.type != "ORTHO":
            raise ValueError("Luminous requires an orthographic scene camera.")
        r = scene.render
        if r.use_border or r.pixel_aspect_x != r.pixel_aspect_y:
            raise ValueError("Disable Render Region and use square pixels.")
        w = r.resolution_x * r.resolution_percentage // 100
        h = r.resolution_y * r.resolution_percentage // 100
        if min(w, h) < 12:
            raise ValueError("Both output dimensions must be at least 12 pixels.")
        data = camera.data
        job = bridge.camera_settings(
            camera.matrix_world,
            data.view_frame(scene=scene),
            [data.clip_start, data.clip_end],
            w,
            h,
        )
        options = scene.luminous
        job.update(
            device=options.device,
            rays=options.rays,
            config=snapshot(options).document(),
        )

        def progress(phase: str) -> None:
            self.update_stats("Luminous", phase)
            if phase.endswith("%"):
                percent = phase[:-1].split()[-1]
                if percent.isdigit():
                    self.update_progress(0.95 * int(percent) / 100)

        self.update_stats("Luminous", "Reading evaluated meshes")
        with tempfile.TemporaryDirectory(dir=out, prefix="frame-") as temp:
            folder = Path(temp)
            bridge.write_scene(folder, job, evaluated_meshes(depsgraph))
            if self.test_break():
                return
            pixels = bridge.execute(folder, config, self.test_break, progress)
            if pixels is None or self.test_break():
                return
            actual = json.loads((folder / "backend.json").read_text())
            self.update_stats("Luminous", f"{actual['shading']} / {actual['rays']}")
            if actual["fallback"]:
                print("Luminous Metal fallback:", actual["fallback"])
                self.report(
                    {"WARNING"},
                    "Metal unavailable. Using Embree CPU for ray queries.",
                )
            buffers = {"Combined": pixels}
            for name in bridge.PASSES:
                buffers[name] = bridge.read_pass(folder, name, w, h)
                self.add_pass(name, 4, "RGBA", layer=depsgraph.view_layer.name)
        result = self.begin_result(0, 0, w, h, layer=depsgraph.view_layer.name)
        try:
            for name, image in buffers.items():
                result.layers[0].passes[name].rect = image.reshape(-1, 4)
        except Exception:
            self.end_result(result, cancel=True)
            raise
        self.end_result(result)
        self.update_progress(1.0)


def section(
    layout: bpy.types.UILayout, title: str, opened: bool = False
) -> bpy.types.UILayout | None:
    key = "luminous_" + title.lower().replace(" ", "_")
    header, body = layout.panel(key, default_closed=not opened)
    header.label(text=title)
    return body


def draw_section(
    layout: bpy.types.UILayout, title: str, scene: bpy.types.Scene
) -> None:
    body = section(layout, title, title == "Render")
    if body is None:
        return
    options = scene.luminous
    if title == "Render":
        body.prop(options, "device", text="Shading")
        body.prop(options, "rays")
        if options.rays == "metal" and options.device not in ("auto", "mps"):
            body.label(text="Metal requires MPS shading", icon="ERROR")
        body.prop(options, "viewport_samples")
        body.prop(options, "viewport_size")
        body.prop(options, "viewport_motion", slider=True)
        body.prop(options, "viewport_threshold")
        body.prop(options, "viewport_temporal")
        body.prop(options, "viewport_svgf")
        body.prop(scene.render, "resolution_percentage", text="Scale")
    elif title == "Camera":
        body.prop(scene, "camera")
        if scene.camera and scene.camera.data.type == "ORTHO":
            body.prop(scene.camera.data, "ortho_scale", text="Ortho Scale")
    for name, spec in tuning.CONTROLS.items():
        if spec.section != title:
            continue
        if isinstance(getattr(tuning.DEFAULT, name), tuple):
            body.label(text=spec.label)
            body.prop(options, name, text="")
        else:
            body.prop(options, name, slider=name == "bounce")


def draw_controls(layout: bpy.types.UILayout, scene: bpy.types.Scene) -> None:
    layout.use_property_split = False
    layout.use_property_decorate = False
    layout.operator("render.render", text="Render Image  ·  F12", icon="RENDER_STILL")
    presets = section(layout, "Presets", True)
    if presets is not None:
        row = presets.row(align=True)
        for name in tuning.PRESETS:
            row.operator("luminous.preset", text=name).preset = name
        row = presets.row(align=True)
        row.operator("luminous.import_settings", text="Import JSON")
        row.operator("luminous.export_settings", text="Export JSON")
    draw_section(layout, "Render", scene)
    draw_section(layout, "Camera", scene)
    for title, children in (
        ("Lighting", ("Key Light", "Fill Light", "Rim Light")),
        ("Materials", ("Skin", "Hair", "Eyes", "Fabric", "Vinyl", "Emission")),
    ):
        body = section(layout, title)
        if body is not None:
            for child in children:
                draw_section(body, child, scene)
    for title in (
        "Global Illumination",
        "Ambient Occlusion",
        "Denoising",
        "Bloom",
        "Color Management",
    ):
        draw_section(layout, title, scene)


class LUMINOUS_PT_sidebar(Panel):
    bl_label = "Luminous Studio"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Luminous"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.operator("luminous.import_character", icon="IMPORT")
        layout.operator("luminous.use_current", icon="SCENE_DATA")
        if context.engine == ENGINE:
            layout.separator()
            layout.prop(context.space_data, "lock_camera", text="Camera to View")
            draw_controls(layout, context.scene)


class LUMINOUS_PT_render(Panel):
    bl_label = "Luminous Studio"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "render"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.engine == ENGINE

    def draw(self, context: bpy.types.Context) -> None:
        draw_controls(self.layout, context.scene)


def import_menu(self: bpy.types.Menu, context: bpy.types.Context) -> None:
    self.layout.operator("luminous.import_character", text="Luminous Character")


CLASSES = (
    LuminousOptions,
    LUMINOUS_OT_preset,
    LUMINOUS_OT_import_settings,
    LUMINOUS_OT_export_settings,
    LUMINOUS_RenderEngine,
    LUMINOUS_OT_import,
    LUMINOUS_OT_current,
    LUMINOUS_PT_sidebar,
    LUMINOUS_PT_render,
)
ADDED_PANELS: list[type[Panel]] = []


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.luminous = PointerProperty(type=LuminousOptions)
    bpy.types.TOPBAR_MT_file_import.append(import_menu)
    for name in (
        "RENDER_PT_format",
        "RENDER_PT_frame_range",
        "RENDER_PT_output",
        "RENDER_PT_post_processing",
        "DATA_PT_context_camera",
        "DATA_PT_lens",
        "DATA_PT_camera",
        "DATA_PT_camera_display",
    ):
        panel = getattr(bpy.types, name, None)
        if panel and ENGINE not in panel.COMPAT_ENGINES:
            panel.COMPAT_ENGINES.add(ENGINE)
            ADDED_PANELS.append(panel)


def unregister() -> None:
    for panel in ADDED_PANELS:
        panel.COMPAT_ENGINES.discard(ENGINE)
    ADDED_PANELS.clear()
    bpy.types.TOPBAR_MT_file_import.remove(import_menu)
    del bpy.types.Scene.luminous
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
