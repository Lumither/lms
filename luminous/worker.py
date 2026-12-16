"""Renders for Blender in a process of its own: `python -m luminous.worker` in a job folder.

scene.json either describes one final render or asks for a viewport session that outlives many requests.
Blender never imports torch or loads its libraries.
"""

import json
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from lms.preparation import materials
from luminous.backend import Backend, select
from luminous.config import Settings
from luminous.device import choose
from luminous.live import History, composite, progressive, reproject
from luminous.renderer import Film, lighting, render, tone_map
from luminous.scene import Mesh, Scene
from luminous.shading import Studio

Job = dict[str, Any]


def character_asset(job: Job) -> Path:
    """The prepared character, or the asset a job names, such as a historical one for comparison."""
    return Path(job["asset"]) if "asset" in job else materials.require()


def film_for(job: Job, device: torch.device, settings: Settings) -> Film:
    camera = job["camera"]
    eye, near, far = camera[3]
    if not 0 <= near < far:
        raise ValueError("Invalid orthographic clipping range")
    span, left, top = job["frame"]
    film = Film(
        job["width"],
        job["height"],
        span,
        left,
        top,
        eye,
        near,
        far,
        torch.tensor(camera[:3], device=device, dtype=torch.float32),
        torch.tensor(job["pivot"], device=device, dtype=torch.float32),
    )
    return film.framed(settings)


class Superseded(Exception):
    """A newer mesh snapshot arrived before we opened the current one."""


def geometry(parts: list[int], generation: int | None = None) -> Iterator[Mesh]:
    with np.load("scene.npz", allow_pickle=False) as data:
        if generation is not None and int(data["generation"]) != generation:
            raise Superseded()
        for i, part in enumerate(parts):
            yield part, data[f"v{i}"], data[f"f{i}"]


def write_pass(name: str, rgb: Tensor) -> None:
    """Blender expects bottom-up, scene-linear, contiguous RGBA pixels."""
    h, w = rgb.shape[:2]
    pixels = np.ones((h, w, 4), dtype=np.float32)
    pixels[:, :, :3] = rgb.cpu().numpy()[::-1]
    # A viewport may be reading the previous sample while we write.
    temp = Path(f"{name}.tmp.npy")
    np.save(temp, pixels, allow_pickle=False)
    temp.replace(f"{name}.npy")


@torch.inference_mode()
def main() -> None:
    job = json.loads(Path("scene.json").read_text())
    if job.get("persistent"):
        serve(job["parent"])
        return
    settings = Settings.parse(job["config"])
    phase = Path("phase")
    device = choose(job["device"])
    threads = 6
    torch.set_num_threads(threads)
    phase.write_text(f"Preparing PyTorch ({device})")
    scene = Scene(
        character_asset(job),
        device,
        geometry=geometry(job["parts"]),
        settings=settings,
    )
    backend = select(scene, threads, job.get("rays", "auto"))
    studio = Studio(scene, backend.query, wavefront=backend.name == "metal")
    label = f"{device} / {backend.name}"
    if backend.fallback:
        print("Metal initialization failed:", backend.fallback, flush=True)
        label += " (fallback)"
    Path("backend.json").write_text(
        json.dumps(
            {"shading": str(device), "rays": backend.name, "fallback": backend.fallback}
        )
    )
    film = film_for(job, device, settings)
    percent = -1

    def progress(value: float) -> None:
        nonlocal percent
        current = int(value * 100)
        if current != percent:
            percent = current
            phase.write_text(f"{label}  {current}%")

    layers = render(
        studio,
        film,
        settings.samples,
        131072,
        settings.seed,
        progress,
    )
    phase.write_text("Denoising and composing passes")
    scale = film.span / film.width
    direct, bounce = lighting(layers, scale, settings)
    write_pass("combined", tone_map(direct + settings.bounce * bounce, settings))
    write_pass("direct", direct)
    write_pass("bounce", bounce)


class Viewport:
    """Keep device allocations, scene, shaders and ray backend across requests."""

    def __init__(self, threads: int) -> None:
        self.threads = threads
        self.scene: Scene | None = None
        self.backend: Backend | None = None
        self.rays = ""
        self.generation = 0
        self.history: History | None = None

    def prepare(self, job: Job) -> tuple[Studio, Film, str]:
        settings = Settings.parse(job["config"])
        device = choose(job["device"])
        meshes = geometry(job["parts"], job["generation"])
        backend = self.backend if self.rays == job["rays"] else None
        action = "reuse"
        if self.scene is None or self.scene.device != device:
            self.scene = Scene(character_asset(job), device, geometry=meshes, settings=settings)
            backend = None
        elif self.generation != job["generation"]:
            if self.scene.update_geometry(meshes) and backend is not None:
                try:
                    backend.query.refit()
                    action = "refit"
                except RuntimeError as exc:
                    print("Refit failed, rebuilding:", exc, flush=True)
                    backend = None
            else:
                backend = None
        if backend is None:
            backend = select(self.scene, self.threads, job["rays"])
            action = "build"
        if settings != self.scene.settings:
            self.scene.apply_settings(settings)
            self.history = None
        if action != "reuse" or not job["temporal"]:
            self.history = None
        self.generation, self.rays = job["generation"], job["rays"]
        self.backend = backend
        studio = Studio(self.scene, backend.query, wavefront=backend.name == "metal")
        return studio, film_for(job, device, settings), action

    def run(self, job: Job, cancelled: Callable[[], bool]) -> None:
        studio, film, action = self.prepare(job)
        if cancelled():
            return
        settings = studio.settings
        assert self.backend is not None
        label = f"{studio.scene.device} / {self.backend.name}"
        if self.backend.fallback:
            label += " (fallback)"

        def publish(frame: History, spp: int, motion: bool, done: bool) -> None:
            rgb = composite(frame, studio, job["svgf"])
            rgba = np.ones((frame.film.height, frame.film.width, 4), dtype=np.float32)
            rgba[:, :, :3] = rgb.cpu().numpy()[::-1]
            if not motion and cancelled():
                return
            info = dict(
                revision=job["revision"],
                generation=job["generation"],
                backend=label,
                width=frame.film.width,
                height=frame.film.height,
                motion=motion,
                bvh=action,
                eyes=bool(studio.scene.eyes_tracked),
                spp=spp,
                target=settings.samples,
                done=done,
                mean=frame.count.mean().item(),
            )
            path = Path("frame.tmp.npz")
            np.savez(path, rgba=rgba, info=json.dumps(info))
            path.replace("frame.npz")

        # Finish one bounded draft during a drag, then skip intervening requests.
        scale = min(job["motion_scale"], 384 / max(film.width, film.height))
        small = replace(
            film,
            width=max(1, round(film.width * scale)),
            height=max(1, round(film.height * scale)),
        )
        seed = (settings.seed + job["revision"]) % (2**31)
        _, draft, _ = next(progressive(studio, small, 1, seed, 0, lambda: False))
        if job["temporal"]:
            if self.history is not None:
                draft = reproject(draft, self.history)
            self.history = draft
        publish(draft, 1, True, False)
        settle = time.monotonic() + 0.16
        while time.monotonic() < settle:
            if cancelled():
                return
            time.sleep(0.01)
        if cancelled():
            return
        for spp, frame, done in progressive(
            studio, film, settings.samples, settings.seed, job["threshold"], cancelled
        ):
            if not done and spp == 1 and self.history is not None:
                frame = reproject(frame, self.history)
            publish(frame, spp, False, done)


def serve(parent: int) -> None:
    threads = 6
    torch.set_num_threads(threads)
    view = Viewport(threads)
    path = Path("request.json")
    last: tuple[int, int] | None = None
    while os.getppid() == parent:
        try:
            stat = path.stat()
        except FileNotFoundError:
            time.sleep(0.01)
            continue
        if last == (stat.st_ino, stat.st_mtime_ns):
            time.sleep(0.01)
            continue
        with path.open() as handle:
            stamp = os.fstat(handle.fileno())
            last = (stamp.st_ino, stamp.st_mtime_ns)
            job = json.load(handle)

        def cancelled() -> bool:
            stat = path.stat()
            return os.getppid() != parent or (stat.st_ino, stat.st_mtime_ns) != last

        try:
            view.run(job, cancelled)
        except Superseded:
            continue


if __name__ == "__main__":
    main()
