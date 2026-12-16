"""One background bake at a time, in the project's Python outside Blender, polled from Blender's main thread.

A result is handed over only while the scene that asked for it is open.
"""

from __future__ import annotations

import atexit
import os
import queue
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import bpy

from lms.physics import Physics
from lms.physics.files import to_toml
from lms.workspace.machine import project_python, worker_environment
from lms.workspace.paths import BUILD, REPOSITORY

Window = tuple[int, int]


@dataclass
class BakeJob:
    """Progress and outcome of the current or last bake. `process` is None when nothing runs."""

    process: subprocess.Popen[str] | None = None
    frames: Window | None = None  # simulated, warm-up included
    progress: float = 0.0
    message: str = ""
    result: str = ""  # cache path
    error: str = ""
    lines: queue.Queue[str] = field(default_factory=queue.Queue)
    on_done: Callable[[Path], None] = lambda _: None  # called on Blender's main thread with the complete cache


JOB = BakeJob()


def start(physics: Physics, sources: dict[str, str], rig_recording: Path, surface: Path, frames: Window, preview: Window | None,
          on_done: Callable[[Path], None]) -> None:
    """Bake `frames` with this physics and hand the result to on_done.

    Raises RuntimeError while another bake runs, and FileNotFoundError without the project environment."""
    global JOB
    if JOB.process is not None:
        raise RuntimeError("A bake is already running")
    python = project_python()
    if not python.exists():
        raise FileNotFoundError("The project environment is missing; run uv run lms prepare")
    request = BUILD / "requests" / f"blender-edit-{os.getpid()}.toml"
    request.parent.mkdir(parents=True, exist_ok=True)
    request.write_text(to_toml(physics, "Edited in Blender", sources))
    command = [str(python), "-B", "-u", "-m", "lms.engine.worker", str(rig_recording), "--surface", str(surface),
               "--preset", str(request), "--frames", f"{frames[0]}-{frames[1]}"]
    if preview is not None:
        command += ["--summarize-from", str(preview[0])]
    process = subprocess.Popen(command, cwd=REPOSITORY, env=worker_environment(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1)
    JOB = BakeJob(process, frames, message="starting", on_done=on_done)
    threading.Thread(target=_read, args=(process, JOB.lines), daemon=True).start()
    bpy.app.timers.register(poll, first_interval=0.5)


def cancel() -> None:
    if JOB.process is not None and JOB.process.poll() is None:
        JOB.process.terminate()


def abandon() -> None:
    """End the job and forget its result, because its scene closes."""
    global JOB
    cancel()
    JOB = BakeJob()


atexit.register(cancel)  # a bake does not outlive the window that shows its progress


def _read(process: subprocess.Popen[str], lines: queue.Queue[str]) -> None:
    assert process.stdout is not None
    for line in process.stdout:
        lines.put(line.rstrip("\n"))


def poll() -> float | None:
    """Timer callback: read the worker's output, redraw, and hand over the result.
    Returns seconds until the next call, None when the job is over."""
    while not JOB.lines.empty():
        _interpret(JOB.lines.get())
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            area.tag_redraw()
    if JOB.process is None or JOB.process.poll() is None:
        return 0.5
    code = JOB.process.returncode
    JOB.process = None
    if code == 0 and JOB.result:
        try:
            JOB.on_done(Path(JOB.result))
            JOB.message = ""
        except Exception as error:  # noqa: BLE001 - shown in the panel; the run shown before stays
            JOB.error = f"The bake is finished but cannot be shown: {error}"
    elif not JOB.error:
        JOB.error = "cancelled" if code < 0 else f"bake failed (exit {code})"
    return None


def _interpret(line: str) -> None:
    if line.startswith("progress "):
        k, n = (int(v) for v in line.split()[1:3])
        JOB.progress, JOB.message = k / max(n, 1), f"frame {k} of {n}"
    elif line.startswith("cache "):
        JOB.result = line.removeprefix("cache ").removesuffix(" (reused)")
    elif line.startswith("error") or "Error" in line or "Traceback" in line:
        JOB.error = (JOB.error + "\n" + line).strip()
    elif line.startswith("log ") and "compensation" in line:
        JOB.message = "rest compensation done"
