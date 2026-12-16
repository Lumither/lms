"""Measures the current frame in the project's Python while the playhead rests: crossings with the thighs, and fabric strain.

Results are kept by run and frame, so one measured for another slot or frame can never be taken for this one.
Drawing them is in lms/blender/drawing.py.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import bpy
import numpy as np

from lms.blender.playing import playback
from lms.evaluation.measured_frames import result_path
from lms.workspace.machine import project_python, worker_environment
from lms.workspace.paths import REPOSITORY

# Entries of a result, by the mesh whose edges they are and what those edges do.
PARTS = ("cloth_crossing", "thigh_crossing", "cloth_touching", "thigh_touching")
REST_S = 0.3  # the playhead must stand still this long before a frame is measured
KEPT = 32  # measured frames in memory


@dataclass(frozen=True)
class Measurement:
    """One frame of one run. Segments [edge, 2, 3] are in armature space.
    A missing measurement is named in `unavailable`."""

    segments: dict[str, np.ndarray]  # by the names in PARTS
    strain: np.ndarray | None  # [edge] relative change of length, without edges that have no rest length
    strain_segments: np.ndarray | None
    strain_edges: np.ndarray | None  # [edge, 2] sheet vertices
    strain_rest: np.ndarray | None  # [edge] metres
    without_rest: int  # edges too short to have a strain
    unavailable: dict[str, str]  # overlay name: reason


Key = tuple[str, int]  # run path, frame


@dataclass
class _Job:
    key: Key
    process: subprocess.Popen[bytes]
    log: IO[bytes]
    out: Path


_results: dict[Key, Measurement] = {}
_failed: dict[Key, str] = {}
_job: _Job | None = None
_seen: tuple[Key | None, int] = (None, 0)  # what the last timer tick saw, and for how many ticks


# ---------------------------------------------------------------------------
# Measuring


def wanted(scene: bpy.types.Scene) -> list[str]:
    return [name for name, on in (("crossings", scene.lms_show_crossings), ("strain", scene.lms_show_strain)) if on]


def key_now(scene: bpy.types.Scene) -> Key | None:
    """What a measurement made now would belong to; None where the run has no frame."""
    run = playback.current(scene)
    return (str(run.path), scene.frame_current) if run is not None and run.position(scene.frame_current) is not None else None


def measurement(scene: bpy.types.Scene) -> Measurement | None:
    key = key_now(scene)
    return _results.get(key) if key else None


def status(scene: bpy.types.Scene) -> str:
    """One line on where the overlays stand for this frame. Reads nothing."""
    run, key = playback.current(scene), key_now(scene)
    if run is None:
        return "Unavailable: this source has no simulated garment"
    if run.garment is None:
        return "Unavailable: this run simulates the skirt as bones, not as a mesh"
    if key is None:
        return f"Unavailable: frame {scene.frame_current} is outside {run.frames}"
    if key in _failed:
        return f"Failed: {_failed[key]}"
    if key not in _results:
        return "Measuring" if _job is not None and _job.key == key else "Waiting for playback to rest" if wanted(scene) else "Not measured"
    reasons = _results[key].unavailable
    return "; ".join(f"{name.title()} unavailable: {reason}" for name, reason in reasons.items()) or "Measured"


def measure(scene: bpy.types.Scene) -> None:
    """Start measuring the current frame, dropping a measurement of any other that still runs.
    Does nothing if the frame is measured, being measured, or cannot be."""
    global _job
    run, key = playback.current(scene), key_now(scene)
    if run is None or run.garment is None or key is None or key in _results or (_job is not None and _job.key == key):
        return
    _failed.pop(key, None)
    stop()
    stored = result_path(run.path, scene.frame_current)
    if stored.exists():
        _keep(key, stored)
        return
    log = tempfile.TemporaryFile()  # read when the process has ended
    process = subprocess.Popen([str(project_python()), "-B", "-m", "lms.metrics.frame_inspection", str(run.path), str(scene.frame_current),
                                str(stored)], cwd=REPOSITORY, env=worker_environment(), stdout=log, stderr=subprocess.STDOUT)
    _job = _Job(key, process, log, stored)


def stop() -> None:
    """End a running measurement. Nothing it would have written is drawn."""
    global _job
    if _job is not None and _job.process.poll() is None:
        _job.process.terminate()
        _job.process.wait()
    _job = None


def collect() -> bool:
    """Take the result of a finished measurement. Returns whether one ended."""
    global _job
    if _job is None or _job.process.poll() is None:
        return False
    job, _job = _job, None
    if job.process.returncode == 0:
        _keep(job.key, job.out)
    else:
        job.log.seek(0)
        _failed[job.key] = (job.log.read().decode(errors="replace").strip().splitlines() or [f"exit {job.process.returncode}"])[-1]
    return True


def _keep(key: Key, path: Path) -> None:
    try:
        with np.load(path) as archive:
            _results[key] = _from_arrays({name: archive[name] for name in archive.files})
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
        _failed[key] = f"{path.name} cannot be read: {error}"
    for old in list(_results)[:-KEPT]:
        del _results[old]


def _from_arrays(arrays: dict[str, np.ndarray]) -> Measurement:
    unavailable = json.loads(str(arrays["unavailable"]))
    if "world" not in arrays:
        return Measurement({}, None, None, None, None, 0, unavailable)
    to_armature = np.linalg.inv(arrays["world"])

    def local(points: np.ndarray) -> np.ndarray:
        return points @ to_armature[:3, :3].T + to_armature[:3, 3]

    segments = {name: local(arrays[name]) for name in PARTS if name in arrays}
    if "strain" not in arrays:
        return Measurement(segments, None, None, None, None, 0, unavailable)
    known = np.isfinite(arrays["strain"])
    return Measurement(segments, arrays["strain"][known], local(arrays["strain_segments"])[known], arrays["strain_edges"][known],
                       arrays["strain_rest"][known], int((~known).sum()), unavailable)


def tick() -> float | None:
    """Timer: take finished results, and measure a frame on which the playhead rests. Ends when no overlay is on."""
    global _seen
    scene = bpy.context.scene
    ended = collect()
    if not hasattr(scene, "lms_show_strain") or not wanted(scene):
        return None if _job is None else REST_S
    key = key_now(scene)
    _seen = (key, _seen[1] + 1 if _seen[0] == key else 0)
    playing = any(window.screen.is_animation_playing for window in bpy.context.window_manager.windows)
    if _seen[1] >= 1 and not playing and key not in _failed:
        before = _job
        measure(scene)
        ended |= before is not _job or key in _results
    if ended:
        redraw()
    return REST_S


def overlays_changed(_owner: Any = None, _context: bpy.types.Context | None = None) -> None:
    if not bpy.app.timers.is_registered(tick):
        bpy.app.timers.register(tick, first_interval=REST_S)
    redraw()


def redraw() -> None:
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def clear() -> None:
    """Forget every measurement and stop a running one, as before another file opens."""
    stop()
    _results.clear()
    _failed.clear()
