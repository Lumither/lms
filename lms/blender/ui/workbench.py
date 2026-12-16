"""N > Eval: what is playing, the shot, bookmarks, inspection and the renderer. Physics and Comparison are in panel.py.

Panels only show state. Every button calls one named function of the module that owns it.
"""

from __future__ import annotations

from collections.abc import Callable

import bpy

from lms.blender import camera, ground, luminous
from lms.blender.playing import overlays, playback, scene_store
from lms.blender.ui import bookmarks, panel
from lms.blender.workers import baking, measuring
from lms.evaluation.shots import CLOSE_HEIGHT, DEFAULT_SHOT, FULL_HEIGHT, GROUND_SHOT, ROTATIONS, View
from lms.frames import Frames
from lms.physics.composition import SCHEMA
from lms.physics.files import resolve_changes

PART_NAMES = {"skirt": "Skirt", "panel": "Panels", "tie": "Tie", "hair": "Hair", "garment": "Garment", "bullet": "Bullet"}


def windows(scene: bpy.types.Scene) -> dict[str, Frames]:
    """Named ranges of the scene's motion that its source covers."""
    coverage = playback.source(scene).coverage
    return {name: frames for name, frames in _windows.items() if coverage.covers(frames)}


_windows: dict[str, Frames] = {}  # of the open scene's motion, read when it opens


def read_windows(scene: bpy.types.Scene) -> None:
    _windows.clear()
    _windows.update(scene_store.clip(scene).motion.windows)


# ---------------------------------------------------------------------------
# Operations behind the buttons


def review_range(context: bpy.types.Context, name: str) -> None:
    """Loop a named window, or with "all" everything the source covers."""
    frames = playback.source(context.scene).coverage if name == "all" else windows(context.scene)[name]
    playback.set_review(context.scene, frames)
    if not frames.first <= context.scene.frame_current <= frames.last:
        context.scene.frame_set(frames.first)


def toggle_part(context: bpy.types.Context, part: str) -> None:
    playback.mute(context.scene, part, not playback.parts(context.scene)[part])


def toggle_overlay(context: bpy.types.Context, name: str) -> None:
    scene, run = context.scene, playback.current(context.scene)
    if name == "guides" and run is not None:
        overlays.show_guides(scene, run, not overlays.visible(overlays.GUIDES))
    elif name == "proxies":
        overlays.show_proxies(scene, run, not overlays.visible(overlays.PROXIES))


def toggle_ground(context: bpy.types.Context, _: str) -> None:
    ground.show(context.scene, not ground.shown())


def view_direction(context: bpy.types.Context, view: str) -> None:
    camera.look(context.space_data, View(view))


def toggle_follow(context: bpy.types.Context, _: str) -> None:
    if context.space_data.lock_object is None:
        camera.follow(context.space_data, context.scene, context.scene.lms_shot.bone)
    else:
        camera.free(context.space_data, context.scene)


def use_shot(context: bpy.types.Context, name: str) -> None:
    """Change the shot: a named one, a view direction, a framing, or what the viewport shows."""
    scene, shot = context.scene, camera.shot(context.scene)
    if name in ROTATIONS:
        shot = type(shot)(shot.bone, ROTATIONS[View(name)], shot.height, shot.offset)
    elif name in ("full", "close"):
        shot = type(shot)(shot.bone, shot.rotation, FULL_HEIGHT if name == "full" else CLOSE_HEIGHT, shot.offset)
    elif name == "from view":
        shot = camera.shot_from_view(context.space_data, scene, context.region)
    elif name != "eval":
        shot = {"default": DEFAULT_SHOT, "ground": GROUND_SHOT}[name]
    camera.set_shot(scene, shot)


def add_bookmark(context: bpy.types.Context, _: str) -> None:
    scene = context.scene
    bookmarks.add(scene, scene.lms_bookmark_label or f"Frame {scene.frame_current}", scene.lms_bookmark_shot)
    scene.lms_bookmark_label = ""


def remove_bookmark(context: bpy.types.Context, index: str) -> None:
    item = context.scene.lms_bookmarks[int(index)]
    bookmarks.remove(context.scene, item.frame, item.saved_label)


def jump_to_bookmark(context: bpy.types.Context, index: str) -> None:
    if context.screen and context.screen.is_animation_playing:
        bpy.ops.screen.animation_cancel(restore_frame=False)
    bookmarks.jump(context.scene, context.scene.lms_bookmarks[int(index)])


def save_shot(context: bpy.types.Context, _: str) -> None:
    bookmarks.save_shot(context.scene)


def restore_shot(context: bpy.types.Context, _: str) -> None:
    bookmarks.restore_shot(context.scene)


def measure_frame(context: bpy.types.Context, _: str) -> None:
    measuring.measure(context.scene)
    measuring.overlays_changed()


def use_renderer(context: bpy.types.Context, name: str) -> None:
    """Switch this viewport. Solid always works; Luminous is loaded here when first asked for."""
    if name == "luminous":
        luminous.activate(context.scene)
    context.space_data.shading.type = "RENDERED" if name == "luminous" else "SOLID"


def apply_overrides(context: bpy.types.Context, _: str) -> None:
    """Change edited settings by name=value pairs (flat or section.key names). Baking applies them."""
    scene = context.scene
    resolved = resolve_changes(SCHEMA.to_record(panel.edited(scene)), scene.xpbd_overrides.split())
    panel.set_edited(scene, resolved.physics)
    if warnings := resolved.warnings():
        print(*warnings, sep="\n")


OPERATIONS: dict[str, Callable[[bpy.types.Context, str], None]] = {f.__name__: f for f in (
    review_range, toggle_part, toggle_overlay, toggle_ground, view_direction, toggle_follow, use_shot, add_bookmark, remove_bookmark,
    jump_to_bookmark, save_shot, restore_shot, measure_frame, use_renderer, apply_overrides)}


class LMS_OT_do(bpy.types.Operator):
    """Run one of the operations above"""

    bl_idname = "lms.do"
    bl_label = "Eval"

    operation: bpy.props.StringProperty()
    value: bpy.props.StringProperty()

    @classmethod
    def description(cls, _context: bpy.types.Context, properties: bpy.types.OperatorProperties) -> str:
        return (OPERATIONS[properties.operation].__doc__ or properties.operation.replace("_", " ").capitalize()).split("\n")[0]

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            OPERATIONS[self.operation](context, self.value)
        except (OSError, RuntimeError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


def button(layout: bpy.types.UILayout, text: str, operation: Callable[..., None], value: str = "", **options: object) -> None:
    shown = layout.operator("lms.do", text=text, **options)
    shown.operation, shown.value = operation.__name__, value


# ---------------------------------------------------------------------------
# Panels


class EvalPanel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Eval"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return playback.SOURCE in context.scene


class LMS_PT_scene(EvalPanel, bpy.types.Panel):
    bl_label = "Scene"
    bl_order = 0

    def draw(self, context: bpy.types.Context) -> None:
        layout, scene = self.layout, context.scene
        clip, playing, run = scene_store.clip(scene), playback.source(scene), playback.current(scene)
        col = layout.column(align=True)
        col.label(text=clip.character.name, icon="ARMATURE_DATA")
        col.label(text=f"{clip.motion.name}  {clip.frames}", icon="ACTION")
        col.label(text=playing.name, icon="FILE_CACHE" if run else "PLAY")
        if run is not None and run.unverified:
            col.label(text=f"Older run, {run.unverified}", icon="INFO")
        button(layout, "Ground", toggle_ground, depress=ground.shown())


class LMS_PT_playback(EvalPanel, bpy.types.Panel):
    bl_label = "Playback"
    bl_order = 1

    def draw(self, context: bpy.types.Context) -> None:
        layout, scene = self.layout, context.scene
        coverage, reviewed = playback.source(scene).coverage, playback.review(scene)
        col = layout.column(align=True)
        col.label(text=f"Frame {scene.frame_current}")
        col.label(text=f"Simulated  {coverage}" if playback.current(scene) else f"Available  {coverage}")
        col.label(text=f"Review  {reviewed}")
        if edits := len(panel.pending_edits(scene)):
            col.label(text=f"{edits} edits not baked", icon="ERROR")
        if not coverage.covers(reviewed):
            box = layout.box()
            box.alert = True
            box.label(text="Review exceeds what is simulated", icon="ERROR")
            button(box, "Review What Is Simulated", review_range, "all")
            if playback.current(scene) is not None and baking.JOB.process is None:
                box.operator("xpbd.bake", text=f"Bake {reviewed}").span = "current"
        row = layout.row(align=True)
        row.prop(scene, "frame_preview_start", text="Start")
        row.prop(scene, "frame_preview_end", text="End")
        row = layout.row(align=True)
        button(row, "All", review_range, "all")
        for name in windows(scene):
            button(row, name.title(), review_range, name)
        playing = context.screen.is_animation_playing
        layout.operator("screen.animation_play", text="Pause" if playing else "Play", icon="PAUSE" if playing else "PLAY")
        layout.prop(scene, "sync_mode", text="Sync")
        if scene.get(playback.SOURCE) == "motion":
            layout.prop(scene.render, "fps", text="Playback FPS")
        self.draw_bookmarks(layout, scene, coverage)

    def draw_bookmarks(self, layout: bpy.types.UILayout, scene: bpy.types.Scene, coverage: Frames) -> None:
        layout.label(text="Bookmarks", icon="BOOKMARKS")
        col = layout.column(align=True)
        for k, item in enumerate(scene.lms_bookmarks):
            row = col.row(align=True)
            jump = row.row(align=True)
            jump.enabled = coverage.first <= item.frame <= coverage.last
            jump.ui_units_x = 4
            button(jump, str(item.frame), jump_to_bookmark, str(k), icon="CAMERA_DATA" if item.shot else "NONE")
            label = row.row(align=True)
            label.enabled = bool(item.saved_label)  # an experiment's bookmark is changed in the experiment
            label.prop(item, "name", text="")
            button(label, "", remove_bookmark, str(k), icon="X")
        row = col.row(align=True)
        row.prop(scene, "lms_bookmark_label", text="")
        row.prop(scene, "lms_bookmark_shot", text="", icon="CAMERA_DATA")
        button(row, "", add_bookmark, icon="ADD")


class LMS_PT_camera(EvalPanel, bpy.types.Panel):
    bl_label = "Camera"
    bl_order = 2

    def draw(self, context: bpy.types.Context) -> None:
        layout, scene, space = self.layout, context.scene, context.space_data
        shot = scene.lms_shot
        layout.prop(shot, "bone", icon="BONE_DATA")
        if shot.problem:
            layout.label(text=shot.problem, icon="ERROR")

        box = layout.box()
        box.label(text="This viewport")
        button(box, "Following Bone" if space.lock_object else "Follow Bone", toggle_follow, depress=space.lock_object is not None)
        row = box.row(align=True)
        for view in View:
            button(row, view.title(), view_direction, view)

        box = layout.box()
        box.label(text="Shot for F12")
        box.prop(scene, "camera", text="")
        if scene.camera is None or scene.camera.name != camera.NAME:
            button(box, "Use the Eval Shot", use_shot, "eval")
            return
        box.prop(shot, "tracking", toggle=True)
        row = box.row(align=True)
        for view in View:
            button(row, view.title(), use_shot, view)
        row = box.row(align=True)
        button(row, "Full Body", use_shot, "full")
        button(row, "Close", use_shot, "close")
        button(row, "Default", use_shot, "default")
        col = box.column(align=True)
        col.prop(shot, "height")
        col.prop(shot, "offset")
        button(box, "Take From Viewport", use_shot, "from view")
        box.operator("view3d.view_camera", text="Look Through", depress=space.region_3d.view_perspective == "CAMERA")
        row = box.row(align=True)
        button(row, "Save Shot", save_shot)
        button(row, "Restore Shot", restore_shot)


class LMS_PT_inspection(EvalPanel, bpy.types.Panel):
    bl_label = "Inspection"
    bl_order = 4

    def draw(self, context: bpy.types.Context) -> None:
        layout, scene = self.layout, context.scene
        run = playback.current(scene)
        if parts := playback.parts(scene):
            layout.label(text="Show (nothing is simulated again)")
            row = layout.row(align=True)
            for part, muted in parts.items():
                button(row, PART_NAMES[part], toggle_part, part, depress=not muted)
        if run is None and scene.get(playback.SOURCE) != "keyed":
            return
        row = layout.row(align=True)
        if run is not None and run.guides is not None:
            button(row, "Guides", toggle_overlay, "guides", depress=overlays.visible(overlays.GUIDES))
        button(row, "Proxies", toggle_overlay, "proxies", depress=overlays.visible(overlays.PROXIES))

        box = layout.box()
        box.active = run is not None and run.garment is not None
        row = box.row(align=True)
        row.prop(scene, "lms_show_crossings", toggle=True)
        row.prop(scene, "lms_show_strain", toggle=True)
        box.label(text=measuring.status(scene))
        if scene.lms_show_strain:
            box.prop(scene, "lms_strain_scale")
        if measuring.wanted(scene):
            box.prop(scene, "lms_xray")
            button(box, "Measure Frame", measure_frame)


class LMS_PT_rendering(EvalPanel, bpy.types.Panel):
    bl_label = "Rendering"
    bl_order = 6

    def draw(self, context: bpy.types.Context) -> None:
        layout, scene = self.layout, context.scene
        rendered = context.space_data.shading.type == "RENDERED"
        row = layout.row(align=True)
        button(row, "Solid", use_renderer, "solid", depress=not rendered)
        button(row, "Luminous", use_renderer, "luminous", depress=rendered and luminous.active(scene))
        if luminous.active(scene):
            layout.prop(scene.luminous, "viewport_samples")
        layout.prop(scene.render, "resolution_percentage", text="F12 Resolution")
        layout.operator("render.render", text=f"Render Frame with {'Luminous' if luminous.active(scene) else 'Solid Shading'}")
        layout.prop(context.space_data.overlay, "show_overlays", text="Blender Overlays")


CLASSES = (bookmarks.LMS_Bookmark, camera.LMS_Shot, LMS_OT_do, LMS_PT_scene, LMS_PT_playback, LMS_PT_camera, LMS_PT_inspection, LMS_PT_rendering)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    S, props = bpy.types.Scene, bpy.props
    S.lms_shot = props.PointerProperty(type=camera.LMS_Shot)
    S.lms_bookmarks = props.CollectionProperty(type=bookmarks.LMS_Bookmark)
    S.lms_bookmark_label = props.StringProperty(name="Label", description="Label of the next bookmark")
    S.lms_bookmark_shot = props.BoolProperty(name="With Shot", description="Save the shot in the bookmark", default=True)
    S.lms_show_crossings = props.BoolProperty(name="Crossings", update=measuring.overlays_changed,
                                              description="Edges where the rendered garment and the thighs pass through each other")
    S.lms_show_strain = props.BoolProperty(name="Strain", update=measuring.overlays_changed,
                                           description="Change of length of every edge of the simulated sheets, relative to rest")
    S.lms_strain_scale = props.FloatProperty(name="Full Color at (%)", default=10, min=0.1, soft_max=50,
                                             update=lambda self, context: measuring.redraw())
    S.lms_xray = props.BoolProperty(name="Draw Through Surfaces", default=True, update=lambda self, context: measuring.redraw())
    S.xpbd_overrides = props.StringProperty(
        name="Overrides", description="Space-separated name=value pairs, e.g. hair_shape_tip=1 substeps=32")
