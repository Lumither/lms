"""Simulate a frame range and publish it as one cache file, or find the identical earlier result."""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeIs

import torch
from torch import Tensor

from lms.engine.cache import write_run
from lms.engine.identity import compensation_key, simulation_identity, source_revision
from lms.engine.run import Run
from lms.frames import Frames
from lms.interop import npz
from lms.motion.recording import Recording
from lms.motion.rig import load_rig_motion
from lms.motion.surface_recording import SurfaceRecording
from lms.physics import ContinueFrom, Physics, files
from lms.physics.bones.diagnostics import movement_summary, per_frame
from lms.physics.bones.simulation import BoneSimulation, simulate_bones
from lms.physics.cloth import MeshGarment
from lms.physics.composition import SCHEMA, bones_of
from lms.physics.contact import SkinnedMesh
from lms.physics.contact.character_surface import CharacterSurface
from lms.physics.parameters import flatten
from lms.workspace.files import publish_text
from lms.workspace.paths import SIMULATIONS

Log = Callable[[str], None]
CHECKPOINT_EVERY = 30  # frames between saved solver states of a bake that covers the whole recording


def bake(physics: Physics, recording: Recording, recorded: Frames, *, cache_dir: Path = SIMULATIONS,
         log: Log = print, summarize_from: int | None = None, sources: Mapping[str, str] | None = None) -> Run:
    """Simulate `recorded` (warm-up included) and return the cache, reusing an identical one.

    log receives one line at a time; `progress K N` lines count frames.
    The cache appears under its final name only when complete, so an interrupted
    or failed bake leaves every earlier cache as it was.
    A diverged garment raises FloatingPointError and leaves `<key>.failed.json` with the reason.

    summarize_from limits the solver summary stored with a new cache to later frames.
    It exists for the Blender panel; a reused cache keeps the summary it was written with.
    sources names who set each value; without it, values that differ from the defaults are attributed to Python."""
    start = _starting_point(physics, recording, recorded, cache_dir)
    identity = simulation_identity(physics, recorded, recording, start.checkpoint)
    path = cache_dir / f"{identity.key}.npz"
    if path.exists():
        log(f"cache {path} (reused)")
        return Run.open(path, reused=True)

    motion = load_rig_motion(recording.rig_motion)
    simulated = Frames(start.frame, recorded.last)
    surface = SurfaceRecording.load(recording.surface) if recording.surface is not None else None

    began = time.perf_counter()
    bone_settings = flatten(bones_of(physics))
    compensation_file = cache_dir.parent / "compensation" / f"{compensation_key(physics, recording.rig_motion)}.npz"
    compensation = npz.read(compensation_file) if compensation_file.exists() else None
    bones = simulate_bones(
        bone_settings, motion, simulated, record_from=recorded.first, start_state=start.solver_state,
        surface=CharacterSurface(surface) if surface is not None and bone_settings.contact != "pmx" else None,
        checkpoint_every=CHECKPOINT_EVERY if recorded == motion.frames else 0, compensation=compensation,
        log=lambda message: log(f"log {message}"), progress=lambda k, n: log(f"progress {k} {n}"))
    bone_seconds = time.perf_counter() - began
    if compensation is None and bones.compensation:
        npz.write(compensation_file, bones.compensation)

    garment_arrays: dict[str, Any] = {}
    garment_timing: dict[str, float] = {}
    if is_mesh_cloth(physics):
        assert surface is not None  # simulation_identity refuses a garment without one
        from lms.physics.cloth import mesh_garment  # a lattice bake loads no code that its identity does not name

        began = time.perf_counter()
        try:
            cloth = mesh_garment.simulate_garment(physics, motion, surface, simulated, recorded.first,
                                                  lambda k, n: log(f"progress {k} {n}"))
        except FloatingPointError as error:
            publish_text(cache_dir / f"{identity.key}.failed.json", json.dumps(dict(reason=str(error), record=identity.record), indent=1))
            raise
        garment_arrays = mesh_garment.playback_arrays(cloth, surface)
        garment_timing = dict(garment_simulate_s=round(time.perf_counter() - began, 1),
                              garment_ms_median=round(1000 * float(cloth.seconds[1:].median()), 2))

    roll = "frame" if bone_settings.hair and bone_settings.hair_model in ("rod", "tree") else "project"
    series, summary = _solver_summary(bones, recorded.first if summarize_from is None else summarize_from, log)
    solver_ms = 1000 * bones.step_seconds[1:]
    provenance = dict(
        identity=identity.key, record=identity.record, sources=dict(sources) if sources is not None else _from_python(physics), frames=[recorded.first, recorded.last],
        inputs=str(recording.rig_motion), surface=str(recording.surface) if identity.record["surface"] else None,
        revision=source_revision(), backend=_backend(physics), roll=roll, **summary,
        timing=dict(simulate_s=round(bone_seconds, 1), ms_median=round(float(solver_ms.median()), 2),
                    ms_p95=round(float(solver_ms.quantile(0.95)), 2), **garment_timing))
    # The cache is published last: its name existing means everything beside it is complete.
    if bones.checkpoints:
        npz.write(path.with_name(f"{path.stem}.ckpt.npz"), dict(
            frames=sorted(bones.checkpoints),
            **{f"{f}/{name}": array for f, state in bones.checkpoints.items() for name, array in state.items()}))
    publish_text(path.with_suffix(".json"), json.dumps(provenance, indent=1, sort_keys=True, default=str))
    write_run(path, bones, motion, roll, physics, series, provenance, garment_arrays)
    log(f"metrics {json.dumps(provenance['metrics'])}")
    log(f"cache {path}")
    return Run.open(path)


# ---------------------------------------------------------------------------
# Where the solver starts


@dataclass(frozen=True)
class _StartingPoint:
    frame: int  # first simulated frame; at or before the first recorded one
    solver_state: dict[str, Any] | None = None
    checkpoint: Path | None = None


def _starting_point(physics: Physics, recording: Recording, recorded: Frames, cache_dir: Path) -> _StartingPoint:
    if not isinstance(physics.solver.start, ContinueFrom):
        return _StartingPoint(recorded.first)
    path, frame, state = reference_checkpoint(physics.solver.start, recorded.first, recording, cache_dir)
    return _StartingPoint(frame, state, path)


def reference_checkpoint(start: ContinueFrom, first: int, recording: Recording, cache_dir: Path = SIMULATIONS
                         ) -> tuple[Path, int, dict[str, Any]]:
    """The latest saved solver state at or before frame `first`: its file, frame and arrays.

    States come from a bake of the whole recording with the named preset.
    Continuing is exact when the settings equal that preset's apart from the start,
    and an approximate start otherwise."""
    frames = npz.read(recording.rig_motion, "frames")["frames"]
    whole = Frames(int(frames[0]), int(frames[-1]))
    reference = simulation_identity(files.load(start.preset), whole, recording)
    path = cache_dir / f"{reference.key}.ckpt.npz"
    if not path.exists():
        raise FileNotFoundError(f"ContinueFrom needs the full-motion bake of preset {start.preset!r} "
                                f"({path.name}): uv run lms bake {start.preset} --frames full")
    earlier = [f for f in npz.read(path, "frames")["frames"].tolist() if f <= first]
    if not earlier:
        raise ValueError(f"no checkpoint at or before frame {first} in {path.name}")
    frame = max(earlier)
    state = npz.read(path, *(name for name in npz.names(path) if name.startswith(f"{frame}/")))
    return path, frame, {name.split("/", 1)[1]: array for name, array in state.items()}


# ---------------------------------------------------------------------------
# What is stored beside the motion


def _solver_summary(bones: BoneSimulation, first: int, log: Log) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Per-frame guide diagnostics, and their summary from frame `first` on (named in `report_from`)."""
    series = per_frame(bones)
    # A raised limb can start inside the cloth as placed; settling cannot always undo that, and the
    # cloth then stays tangled for the whole run.
    overlap = {part: round(1000 * float(series[f"{part}_body_pen"][0]), 1) for part in ("skirt", "panel", "tie", "hair")
               if f"{part}_body_pen" in series}
    for part in ("skirt", "panel"):
        if overlap.get(part, 0) > 10:
            log(f"warning initial overlap: {part} starts {overlap[part]} mm inside the body at frame {bones.frames.first}; "
                f"start the bake at another frame (a different warm-up) or bake the full motion")
    k = max(0, first - bones.frames.first)
    diagnostics = {name: dict(median=float(v[k:].quantile(0.5)), p99=float(v[k:].quantile(0.99)), max=float(v[k:].max()))
                   for name, v in series.items()}
    return series, dict(report_from=first, initial_overlap_mm=overlap, diagnostics=diagnostics, metrics=movement_summary(bones, first))


def _backend(physics: Physics) -> dict[str, str]:
    """What executed the simulation, as opposed to what was configured."""
    backend = dict(python=platform.python_version(), torch=torch.__version__, machine=platform.machine())
    if isinstance(physics.garment, MeshGarment):
        contact = physics.garment.body_contact
        backend["garment_body_query"] = "none" if contact is None else "native" if isinstance(contact, SkinnedMesh) else "torch, cpu"
    return backend


def _from_python(physics: Physics) -> dict[str, str]:
    record = SCHEMA.to_record(physics)
    return {name: "default" if record[name] == SCHEMA.defaults[name] else "Python" for name in SCHEMA.read(physics)}


def is_mesh_cloth(physics: Physics) -> TypeIs[Physics[MeshGarment]]:
    return isinstance(physics.garment, MeshGarment)
