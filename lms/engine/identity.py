"""Names a simulation by everything that can change its result, and nothing else.

Camera, lighting, review range and metrics are deliberately absent: changing them must reuse the simulation.
Code is identified per file, so a recorded identity can be traced to its sources.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from lms.assets import YYB_RIG
from lms.configuration import ConfigError
from lms.engine.format import RECORD_VERSION
from lms.frames import Frames
from lms.motion.recording import Recording
from lms.physics import Physics
from lms.physics.cloth import MeshGarment
from lms.physics.composition import SCHEMA, bones_of
from lms.physics.contact import GridSDF, NeuralSDF, PmxCapsules
from lms.workspace import native_libraries
from lms.workspace.digests import file_digest
from lms.workspace.paths import BONE_LIBRARY, GARMENT_LIBRARY, REPOSITORY

# Every module that a bake loads is listed here, or in tests/test_architecture.py with the reason why it cannot change a result.
_SHARED = ("csrc/contact.cpp", "csrc/contact.h", "lms/frames.py", "lms/geometry.py", "lms/interop/npz.py", "lms/motion/bone_channels.py",
           "lms/motion/character.py", "lms/motion/rig.py", "lms/motion/rotations.py", "lms/motion/skinning.py", "lms/motion/surface_recording.py",
           "lms/physics/native.py", "lms/physics/contact/capsules.py", "lms/physics/contact/triangle_tree.py")
BONE_SOURCES = (*_SHARED, "csrc/bones.cpp", "lms/physics/guides.py", "lms/physics/rods.py", "lms/physics/cloth/lattice.py",
                "lms/physics/hair/strands.py", "lms/physics/tie/guides.py", "lms/physics/contact/character_surface.py",
                "lms/physics/contact/bone_rules.py", "lms/physics/bones/construction.py", "lms/physics/bones/solver.py",
                "lms/physics/bones/simulation.py", "lms/physics/bones/compensation.py")
GARMENT_SOURCES = (*_SHARED, "csrc/garment.cpp", "lms/physics/contact/body_queries.py", "lms/physics/contact/lower_body.py",
                   "lms/physics/cloth/mesh_garment.py", "lms/physics/cloth/mesh_solver.py", "lms/physics/cloth/sheets.py",
                   "lms/physics/cloth/embedding.py")
FIELD_SOURCES = ("lms/physics/contact/body_fields.py",)
BAKE_SOURCES = ("lms/engine/bake.py", "lms/engine/cache.py")  # combine the solvers' results and store them
# What measures a finished run. None of it is part of a simulation's name.
MEASURING_SOURCES = ("csrc/contact.cpp", "csrc/contact.h", "csrc/bones.cpp", "csrc/garment.cpp", "lms/frames.py", "lms/geometry.py", "lms/interop/npz.py",
                     "lms/motion/rotations.py", "lms/motion/skinning.py", "lms/motion/surface_recording.py", "lms/physics/native.py",
                     "lms/physics/contact/character_surface.py", "lms/physics/contact/lower_body.py", "lms/physics/contact/triangle_tree.py",
                     "lms/physics/cloth/embedding.py", "lms/physics/cloth/sheets.py", "lms/metrics/crossings.py", "lms/metrics/frame_inspection.py")


@dataclass(frozen=True)
class Identity:
    key: str  # cache file stem
    record: dict[str, Any]  # what the key hashes; stored with the result


def simulation_code(physics: Physics) -> dict[str, str]:
    """SHA-256 of every source this configuration runs and of the libraries compiled from them.

    The library is listed next to its sources because it is what executes:
    a library older than its source must not share results with a rebuilt one.
    tests/test_architecture.py checks that a bake loads no module missing from these lists."""
    files, libraries = {*BAKE_SOURCES, *BONE_SOURCES}, [BONE_LIBRARY]
    if isinstance(physics.garment, MeshGarment):
        files |= set(GARMENT_SOURCES)
        libraries.append(GARMENT_LIBRARY)
        if isinstance(physics.garment.body_contact, GridSDF | NeuralSDF):
            files |= set(FIELD_SOURCES)
    return _code_digests(files, libraries)


def _code_digests(files: Iterable[str], libraries: Iterable[Path]) -> dict[str, str]:
    paths = {name: REPOSITORY / name for name in sorted(files)} | {library.name: library for library in libraries}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {', '.join(missing)}. Build the solvers with {native_libraries.REPAIR}")
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


def field_file(physics: Physics) -> Path | None:
    """The stored grid or network weights the garment's body query reads, if any.
    Raises FileNotFoundError with the command that makes it if it is missing."""
    contact = physics.garment.body_contact if isinstance(physics.garment, MeshGarment) else None
    if not isinstance(contact, GridSDF | NeuralSDF):
        return None
    from lms.physics.contact import body_fields  # loads PyTorch

    path, step = (body_fields.GRID, "grid") if isinstance(contact, GridSDF) else (body_fields.NETWORK, "neural-data, then neural-train")
    if not path.exists():
        raise FileNotFoundError(f"{type(contact).__name__} needs {path.name}; run uv run python -m experiments.fit_body_fields {step}")
    return path


def simulation_identity(physics: Physics, recorded: Frames, recording: Recording, checkpoint: Path | None = None) -> Identity:
    """Equal for equal simulations, whether described in Python, a file, on the command line or in Blender.

    recorded starts at the first frame the cache contains,
    warm-up included. checkpoint is the solver state a continued run starts from.
    Raises ConfigError if the settings need the character surface and the recording has none."""
    import torch  # its version is part of the name, and only the installed library knows it exactly

    reads_surface = not isinstance(physics.contact, PmxCapsules) or isinstance(physics.garment, MeshGarment)
    if reads_surface and recording.surface is None:
        raise ConfigError("These settings collide with the skinned character and need its surface recording "
                          "(uv run lms prepare-clip)")
    record: dict[str, Any] = dict(
        schema=RECORD_VERSION, params=SCHEMA.to_record(physics), frames=[recorded.first, recorded.last],
        inputs=file_digest(recording.rig_motion),
        surface=file_digest(recording.surface) if reads_surface and recording.surface is not None else None,
        binding=asdict(YYB_RIG), code=simulation_code(physics), arithmetic=dict(torch=torch.__version__, device="cpu", dtype="float64"))
    if (field := field_file(physics)) is not None:
        record["field"] = {"file": field.name, "sha256": file_digest(field)}
    if checkpoint is not None:
        record["checkpoint"] = file_digest(checkpoint)
    return Identity(_key(record), record)


def measuring_code() -> str:
    """Digest of the code that measures finished runs, for naming stored measurements."""
    return hashlib.sha256(b"".join((REPOSITORY / source).read_bytes() for source in MEASURING_SOURCES)).hexdigest()[:16]


def compensation_key(physics: Physics, rig_motion: Path) -> str:
    """Identity of a rest-compensation result.
    It runs in the bind pose without contact,
    so neither the start of the motion nor the triangle-mesh garment matters to it."""
    bones = SCHEMA.to_record(bones_of(physics))
    physical = {k: v for k, v in bones.items() if not k.startswith(("garment_", "init"))}
    return _key(dict(schema=RECORD_VERSION, params=physical, inputs=file_digest(rig_motion),
                     binding=asdict(YYB_RIG), code=_code_digests(BONE_SOURCES, [BONE_LIBRARY])))


def _key(record: dict[str, Any]) -> str:
    text = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def source_revision() -> dict[str, Any]:
    """The commit checked out and the files that differ from it, for provenance.
    Empty outside git."""
    def git(*arguments: str) -> str:
        return subprocess.run(("git", "-C", str(REPOSITORY), *arguments), capture_output=True, text=True, check=True).stdout

    try:
        changed = git("status", "--porcelain", "--", "lms", "csrc", "configs", "experiments")
        return dict(commit=git("rev-parse", "HEAD").strip(), changed=[line[3:] for line in changed.splitlines()])
    except (OSError, subprocess.CalledProcessError):
        return {}
