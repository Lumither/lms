"""Array boundary between Blender's evaluated scene and Luminous workers."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING or not Path(__file__).with_name("yyb.py").exists():
    from luminous import yyb
else:  # the installed add-on carries its own copy
    from . import yyb

Vertices: TypeAlias = npt.NDArray[np.float32]
Indices: TypeAlias = npt.NDArray[np.int32]
Mesh: TypeAlias = tuple[Vertices, Indices]
Job: TypeAlias = dict[str, Any]
PASSES = ("Direct", "Bounce")

UNITS = 1200.0
ORIGIN = np.array([617.0, 2220.0, 0.0])
# Blender: +X right, +Z up, -Y toward the viewer. Luminous: +Y down.
BASIS = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
PIVOT = np.array([681.0, 1000.0, 0.0])


def camera_settings(
    transform: npt.ArrayLike,
    corners: npt.ArrayLike,
    clip: Sequence[float],
    width: int,
    height: int,
) -> Job:
    matrix = np.asarray(transform, dtype=float)
    axes = matrix[:3, :3]
    axes = axes / np.linalg.norm(axes, axis=0)
    rotation = np.diag([1.0, -1.0, 1.0]) @ axes.T @ BASIS.T
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5):
        raise ValueError("Remove shear or zero scale from the camera transform.")
    center = ORIGIN + UNITS * (BASIS @ matrix[:3, 3])
    eye = PIVOT + rotation @ (center - PIVOT)
    xy = np.asarray(corners, dtype=float)[:, :2] * UNITS
    span, vertical = np.ptp(xy, axis=0)
    if span <= 0 or not np.isclose(span * height, vertical * width, rtol=0.002):
        raise ValueError("Use square pixels and a non-empty camera frame.")
    frame = [span, eye[0] + xy[:, 0].min(), eye[1] - xy[:, 1].max()]
    camera = np.vstack((rotation, [eye[2], clip[0] * UNITS, clip[1] * UNITS]))
    return {
        "width": width,
        "height": height,
        "frame": frame,
        "camera": camera.tolist(),
        "pivot": PIVOT.tolist(),
    }


def transform_mesh(
    position: npt.NDArray[Any],
    normal: npt.NDArray[Any],
    uv: npt.NDArray[Any],
    matrix: npt.ArrayLike,
) -> Vertices:
    world = np.asarray(matrix, dtype=float)
    linear = BASIS @ world[:3, :3]
    translation = BASIS @ world[:3, 3]
    xyz = (position @ linear.T + translation) * UNITS + ORIGIN
    vectors = normal @ np.linalg.inv(linear)
    vectors /= np.maximum(1.0e-12, np.linalg.norm(vectors, axis=1, keepdims=True))
    result = np.column_stack((xyz, vectors, uv)).astype("<f4")
    if not np.isfinite(result).all():
        raise ValueError("Invalid mesh coordinates or normals.")
    return result


class MeshObject(Protocol):
    """Blender object operations used by the NumPy export boundary."""

    name: str

    def __contains__(self, key: str) -> bool: ...
    def __getitem__(self, key: str) -> int: ...
    def to_mesh(self) -> EvaluatedMesh: ...
    def to_mesh_clear(self) -> None: ...


class MeshCollection(Protocol):
    def __len__(self) -> int: ...
    def foreach_get(self, key: str, data: npt.NDArray[Any]) -> None: ...


class UVLayer(Protocol):
    uv: MeshCollection


class UVLayers(Protocol):
    active: UVLayer | None


class EvaluatedMesh(Protocol):
    vertices: MeshCollection
    loops: MeshCollection
    loop_triangles: MeshCollection
    corner_normals: MeshCollection
    uv_layers: UVLayers

    def calc_loop_triangles(self) -> None: ...


def extract(obj: MeshObject, matrix: npt.ArrayLike, part: int) -> Mesh | None:
    # Retain split normals and UV seams, but weld matching corners back
    # together so the native renderer can accumulate hair tangents.
    mesh = obj.to_mesh()
    try:
        mesh.calc_loop_triangles()
        if not mesh.loop_triangles:
            return None

        def read(
            items: MeshCollection,
            key: str,
            size: int,
            dtype: npt.DTypeLike = np.float32,
        ) -> npt.NDArray[Any]:
            result = np.empty(len(items) * size, dtype=dtype)
            items.foreach_get(key, result)
            return result.reshape(-1, size)

        positions = read(mesh.vertices, "co", 3)
        corners = read(mesh.loops, "vertex_index", 1, np.int32).ravel()
        normal = read(mesh.corner_normals, "vector", 3)
        faces = read(mesh.loop_triangles, "loops", 3, np.int32)
        if part < yyb.STAND:
            layer = mesh.uv_layers.active
            if layer is None:
                raise ValueError(f"{obj.name} has no active UV map.")
            uv = read(layer.uv, "vector", 2)
            uv[:, 1] = 1 - uv[:, 1]
        else:
            uv = np.zeros((len(corners), 2), dtype=np.float32)
        key = np.empty(
            len(corners), dtype=[("vertex", "i4"), ("normal", "3f4"), ("uv", "2f4")]
        )
        key["vertex"], key["normal"], key["uv"] = corners, normal, uv
        packed = key.view(f"V{key.itemsize}")
        _, first, index = np.unique(packed, return_index=True, return_inverse=True)
        v = transform_mesh(positions[corners[first]], normal[first], uv[first], matrix)
        # Undo the Y reflection applied by the GLB exporter.
        return v, index.ravel()[faces[:, ::-1]].astype("<i4")
    finally:
        obj.to_mesh_clear()


class CornerMap:
    """Per-part welded corners of a deforming mesh with fixed topology.

    Corners weld by vertex and UV only. A PMX vertex has one normal, so each welded
    vertex takes the mean of its corner normals every frame.
    """

    def __init__(self, mesh: EvaluatedMesh, slots: Sequence[int]) -> None:
        mesh.calc_loop_triangles()
        self.corners = _read(mesh.loops, "vertex_index", 1, np.int32).ravel()
        layer = mesh.uv_layers.active
        if layer is None:
            raise ValueError("The mesh has no active UV map.")
        uv = _read(layer.uv, "vector", 2)
        uv[:, 1] = 1 - uv[:, 1]
        tris = _read(mesh.loop_triangles, "loops", 3, np.int32)
        slot = _read(mesh.loop_triangles, "material_index", 1, np.int32).ravel()
        self.parts: list[tuple[int, Indices, Indices, Indices, Indices, npt.NDArray[np.float32], Indices]] = []
        for index, part in enumerate(slots):
            faces = tris[slot == index]
            if not len(faces):
                continue
            loops = np.unique(faces).astype(np.int32)
            key = np.empty(len(loops), dtype=[("vertex", "i4"), ("uv", "2f4")])
            key["vertex"], key["uv"] = self.corners[loops], uv[loops]
            # Structured sort compares fields numerically: PMX vertex order, then UV.
            _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
            weld = np.empty(len(uv), dtype=np.int32)
            weld[loops] = inverse.ravel()
            reps = loops[first]
            self.parts.append(
                (part, loops, weld[loops], self.corners[reps], reps, uv[reps], weld[faces][:, ::-1].astype("<i4"))
            )

    def matches(self, mesh: EvaluatedMesh) -> bool:
        if len(mesh.loops) != len(self.corners):
            return False
        return bool(
            np.array_equal(_read(mesh.loops, "vertex_index", 1, np.int32).ravel(), self.corners)
        )

    def extract(self, mesh: EvaluatedMesh, matrix: npt.ArrayLike) -> list[tuple[int, Mesh]]:
        positions = _read(mesh.vertices, "co", 3)
        normal = _read(mesh.corner_normals, "vector", 3)
        result = []
        for part, loops, weld, vertex, first, uv, faces in self.parts:
            n = np.column_stack(
                [np.bincount(weld, normal[loops, i], len(vertex)) for i in range(3)]
            )
            # Opposed corners can cancel; keep one of them instead of a zero normal.
            weak = np.linalg.norm(n, axis=1) < 1e-3
            n[weak] = normal[first[weak]]
            result.append((part, (transform_mesh(positions[vertex], n, uv, matrix), faces)))
        return result


def _read(
    items: MeshCollection, key: str, size: int, dtype: npt.DTypeLike = np.float32
) -> npt.NDArray[Any]:
    result = np.empty(len(items) * size, dtype=dtype)
    items.foreach_get(key, result)
    return result.reshape(-1, size)


def extract_parts(
    obj: MeshObject,
    matrix: npt.ArrayLike,
    slots: Sequence[int],
    maps: dict[int, CornerMap],
    key: int,
) -> list[tuple[int, Mesh]]:
    """Split a multi-material mesh into Luminous parts, reusing its corner map."""
    mesh = obj.to_mesh()
    try:
        cached = maps.get(key)
        if cached is None or not cached.matches(mesh):
            cached = maps[key] = CornerMap(mesh, slots)
        return cached.extract(mesh, matrix)
    finally:
        obj.to_mesh_clear()


def slot_parts(obj: Any) -> list[int] | None:
    """Parts per material slot of an untagged MMD Tools YYB mesh, or None."""
    if part_index(obj) is not None:
        return None
    names = []
    for slot in obj.material_slots:
        material = slot.material
        mmd = getattr(material, "mmd_material", None)
        names.append(mmd.name_j if mmd and mmd.name_j else material.name if material else "")
    return yyb.parts(names)


def part_index(obj: MeshObject) -> int | None:
    return int(obj["luminousPart"]) if "luminousPart" in obj else None


def write_meshes(
    folder: Path, meshes: Iterable[tuple[int, Mesh]], generation: int
) -> list[int]:
    payload = {}
    parts = []
    for part, (v, f) in meshes:
        idx = len(parts)
        payload[f"v{idx}"] = v
        payload[f"f{idx}"] = f
        parts.append(part)
    if not parts:
        raise ValueError("No visible mesh that Luminous knows")
    temp = folder / "scene.tmp.npz"
    np.savez(temp, generation=np.array(generation), **payload)
    temp.replace(folder / "scene.npz")
    return parts


def write_scene(
    folder: Path, settings: Job, meshes: Iterable[tuple[int, Mesh]]
) -> None:
    parts = write_meshes(folder, meshes, 0)
    (folder / "scene.json").write_text(
        json.dumps(dict(settings, parts=parts), allow_nan=False)
    )


def read_pass(
    folder: Path, name: str, width: int, height: int
) -> npt.NDArray[np.float32]:
    if name not in ("Combined", *PASSES):
        raise ValueError(f"Unknown pass {name}")
    pixels = np.load(folder / f"{name.lower()}.npy", allow_pickle=False)
    if (
        pixels.dtype != np.float32
        or pixels.shape != (height, width, 4)
        or not np.isfinite(pixels).all()
    ):
        raise RuntimeError(f"The renderer returned an invalid {name} image.")
    return pixels


def character_asset(runtime: Mapping[str, str]) -> Path:
    """The prepared character. Raises RuntimeError with the command that makes it if it is missing or outdated."""
    done = subprocess.run([runtime["python"], "-B", "-m", "lms.preparation.materials"], env=worker_environment(runtime),
                          capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr.strip().removeprefix("error ") or "The prepared character was not found")
    return Path(done.stdout.strip())


def worker_environment(runtime: Mapping[str, str]) -> dict[str, str]:
    """Find the checkout's packages, and keep Blender's own interpreter settings out."""
    env = dict(os.environ)
    for key in ("PYTHONHOME", "PYTHONPATH", "PYTHONEXECUTABLE", "__PYVENV_LAUNCHER__"):
        env.pop(key, None)
    return env | {"PYTHONPATH": runtime["root"]}


def start_worker(folder: Path, runtime: Mapping[str, str]) -> subprocess.Popen[bytes]:
    """Start Luminous on a job folder. A .blend file has no say in what is executed."""
    log_path = folder / "worker.log"
    with log_path.open("w") as log:
        return subprocess.Popen(
            [runtime["python"], "-B", "-m", "luminous.worker"],
            cwd=folder,
            env=worker_environment(runtime),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def stop_worker(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            proc.wait()


def check_worker(folder: Path, proc: subprocess.Popen[bytes]) -> None:
    log_path = folder / "worker.log"
    if proc.returncode:
        raise RuntimeError(
            log_path.read_text()[-1200:] or f"Worker exited {proc.returncode}"
        )


def execute(
    folder: Path,
    runtime: Mapping[str, str],
    cancelled: Callable[[], bool] = lambda: False,
    progress: Callable[[str], None] = lambda value: None,
) -> npt.NDArray[np.float32] | None:
    job = json.loads((folder / "scene.json").read_text())
    proc = start_worker(folder, runtime)
    try:
        phase = ""
        while proc.poll() is None:
            if cancelled():
                return None
            path = folder / "phase"
            latest = path.read_text() if path.exists() else ""
            if latest and phase != latest:
                progress(latest)
                phase = latest
            time.sleep(0.08)
    finally:
        stop_worker(proc)
    check_worker(folder, proc)
    return read_pass(folder, "Combined", job["width"], job["height"])


class Session:
    """One latest-request mailbox and one atomic frame per viewport."""

    def __init__(self, out: Path, runtime: Mapping[str, str]) -> None:
        self.folder = tempfile.TemporaryDirectory(dir=out, prefix="viewport-")
        self.path = Path(self.folder.name)
        self.revision = self.generation = 0
        self.parts: list[int] = []
        self.last: tuple[int, int] | None = None
        (self.path / "scene.json").write_text(
            json.dumps({"persistent": True, "parent": os.getpid()})
        )
        self.proc = start_worker(self.path, runtime)

    def close(self) -> None:
        stop_worker(self.proc)
        self.folder.cleanup()

    def submit(
        self, job: Job, meshes: Iterable[tuple[int, Mesh]] | None = None
    ) -> None:
        if meshes is not None:
            self.parts = write_meshes(self.path, meshes, self.generation + 1)
            self.generation += 1
        if not self.parts:
            raise ValueError("First preview request needs geometry")
        self.revision += 1
        request = dict(
            job, revision=self.revision, generation=self.generation, parts=self.parts
        )
        temp = self.path / "request.tmp"
        temp.write_text(json.dumps(request, allow_nan=False))
        temp.replace(self.path / "request.json")

    def receive(self) -> tuple[Job, npt.NDArray[np.float32]] | None:
        if self.proc.poll() is not None:
            check_worker(self.path, self.proc)
            raise RuntimeError("Viewport worker stopped")
        try:
            handle = (self.path / "frame.npz").open("rb")
        except FileNotFoundError:
            return None
        with handle:
            stat = os.fstat(handle.fileno())
            stamp = (stat.st_ino, stat.st_mtime_ns)
            if stamp == self.last:
                return None
            self.last = stamp
            with np.load(handle, allow_pickle=False) as data:
                info = json.loads(str(data["info"].item()))
                # Permit in-flight motion frames during a continuous drag.
                if info["generation"] != self.generation or (
                    info["revision"] != self.revision and not info["motion"]
                ):
                    return None
                rgba = data["rgba"]
                if (
                    rgba.dtype != np.float32
                    or rgba.shape != (info["height"], info["width"], 4)
                    or not np.isfinite(rgba).all()
                ):
                    raise RuntimeError("Invalid viewport frame")
                return info, rgba
