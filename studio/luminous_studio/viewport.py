"""Per-view progressive Torch preview. Blender API calls stay on the UI thread."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import bpy
import gpu
import numpy as np
import numpy.typing as npt
from gpu_extras.presets import draw_texture_2d
from mathutils import Matrix

from . import bridge


def projection(
    context: bpy.types.Context, scene: bpy.types.Scene, limit: int
) -> bridge.Job:
    """Map the visible orthographic region including camera-view zoom and pan."""
    rv = context.region_data
    if rv.is_perspective:
        raise ValueError("Use Orthographic or an orthographic Camera view")
    region = context.region
    scale = min(1.0, limit / max(1, region.width, region.height))
    width, height = (
        max(12, round(region.width * scale)),
        max(12, round(region.height * scale)),
    )
    projection = np.asarray(rv.window_matrix, dtype=float)
    transform = np.linalg.inv(np.asarray(rv.view_matrix, dtype=float))
    center = -projection[:2, 3] / np.diag(projection)[:2]
    half = np.array([1.0, height / width]) / projection[0, 0]
    if rv.view_perspective == "CAMERA" and scene.camera:
        data = scene.camera.data
        clip = [data.clip_start, data.clip_end]
    else:
        # The free orthographic view origin lies at the orbit center.
        distance = context.space_data.clip_end
        transform[:3, 3] += transform[:3, 2] * distance
        clip = [0.0, 2 * distance]
    return bridge.camera_settings(
        transform, np.stack((center - half, center + half)), clip, width, height
    )


class Preview:
    def __init__(self) -> None:
        self.key = ""
        self.dirty = True
        self.waiting_for_mesh = False
        self.signature: tuple[object, ...] = ()
        self.done = False
        self.status = ""
        self.session: bridge.Session | None = None
        self.texture: gpu.types.GPUTexture | None = None
        self.asked = False

    def stop(self) -> None:
        self.waiting_for_mesh = False
        if self.session is not None:
            self.session.close()
            self.session = None

    def update(self, depsgraph: bpy.types.Depsgraph) -> None:
        # Object deletion, instance visibility and parent transforms can change
        # the visible set without a geometry update on the source mesh.
        visible: list[object] = []
        for instance in depsgraph.object_instances:
            obj = instance.object
            if (
                obj.type != "MESH"
                or obj.hide_render
                or not getattr(instance, "show_self", True)
            ):
                continue
            part = bridge.part_index(obj)
            if part is None and bridge.slot_parts(obj) is not None:
                part = -1
            if part is not None:
                visible.append(
                    (
                        obj.original.as_pointer(),
                        part,
                        # A moving rig can leave the mesh transform unchanged.
                        depsgraph.scene_eval.frame_current_final
                        if part == -1
                        else None,
                        tuple(tuple(row) for row in instance.matrix_world),
                    )
                )
        signature = tuple(visible)
        if signature != self.signature:
            self.signature = signature
            self.dirty = True
        for change in depsgraph.updates:
            item = change.id
            if isinstance(item, bpy.types.Mesh) or (
                isinstance(item, bpy.types.Object)
                and item.type == "MESH"
                and change.is_updated_geometry
            ):
                self.dirty = True
                break

    def wake(self, area: bpy.types.Area) -> None:
        if self.asked:
            return
        self.asked = True

        def redraw() -> None:
            self.asked = False
            try:
                area.tag_redraw()
            except ReferenceError:
                pass

        bpy.app.timers.register(redraw, first_interval=0.025)

    def poll(
        self,
        job: bridge.Job,
        runtime: dict[str, str],
        out: Path,
        meshes: Iterable[tuple[int, bridge.Mesh]],
    ) -> None:
        key = json.dumps(job, sort_keys=True)
        # Playback may advance faster than a draft. Consume it before replacing
        # its geometry generation. Leave dirty set until the latest pose can be
        # extracted, so intermediate frames cost neither a mesh export nor a refit.
        if self.session is not None and not self.done:
            result = self.session.receive()
            if result is not None:
                self.waiting_for_mesh = False
                info, pixels = result
                self.show_frame(info, pixels, job["threshold"])
        if self.dirty and self.waiting_for_mesh:
            return
        if self.dirty or key != self.key:
            self.key = key
            self.done = False
            first = self.session is None
            if self.session is None:
                self.session = bridge.Session(out, runtime)
            upload = first or self.dirty
            self.session.submit(job, meshes if upload else None)
            self.waiting_for_mesh |= upload
            self.dirty = False
            if first:
                self.status = "Preparing preview"
            elif not self.waiting_for_mesh or self.texture is None:
                self.status = "Updating view"

    def show_frame(
        self, info: bridge.Job, pixels: npt.NDArray[np.float32], threshold: float
    ) -> None:
        w, h = info["width"], info["height"]
        buf = gpu.types.Buffer("FLOAT", pixels.size, pixels.ravel())
        self.texture = gpu.types.GPUTexture((w, h), format="RGBA16F", data=buf)
        self.done = info["done"]
        if info["motion"]:
            stage = f"Motion  {w} × {h}"
        else:
            stage = f"{info['spp']}/{info['target']} spp"
            if self.done and threshold:
                stage += f"  ·  {info['mean']:.1f} avg"
        self.status = f"{info['backend']}  ·  {stage}"

    def draw(self) -> None:
        if self.texture is None:
            return
        old = gpu.matrix.get_projection_matrix()
        with gpu.matrix.push_pop():
            try:
                gpu.matrix.load_identity()
                gpu.matrix.load_projection_matrix(Matrix.Identity(4))
                draw_texture_2d(self.texture, (-1.0, -1.0), 2.0, 2.0)
            finally:
                gpu.matrix.load_projection_matrix(old)
