"""Recordings and scenes of a clip: what each is made from, and where it is kept.

A file is named by its inputs: cache/clips/CHARACTER/MOTION/rig-<key>.npz.
If the file exists it is complete and current, and a changed input asks for a new file beside the old one.
Building them is in lms/preparation/clips.py. Nothing here starts Blender.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from lms import assets
from lms.assets import Character, Motion, Pivots
from lms.frames import Frames
from lms.motion.recording import Recording
from lms.workspace.blender_process import MMD_TOOLS_VERSION
from lms.workspace.digests import file_digest, known_digest
from lms.workspace.machine import WorkspaceError, blender_version, require_blender, resolve
from lms.workspace.paths import CLIPS, REPOSITORY

# Sources whose change can alter an output. tests/test_clip_files.py compares them with the actual imports.
_IMPORT = ("lms/blender/building/mmd.py", "lms/blender/building/scenes.py", "lms/blender/building/staging.py")
_STAGED = (*_IMPORT, "lms/blender/building/read_rig.py", "lms/interop/rig_snapshot.py", "lms/motion/character.py")
SOURCES = {
    "motion": _IMPORT,
    "bullet": (*_IMPORT, "lms/blender/building/bullet.py"),
    "player": (*_STAGED, "lms/blender/playing/scene_store.py"),
    "rig": _STAGED,
    "surface": (*_STAGED, "lms/blender/building/record_surface.py"),
}


@dataclass(frozen=True)
class ClipFile:
    """One recording or scene, existing or not."""

    path: Path
    record: dict[str, Any]  # every input that names it; stored beside it as JSON

    @property
    def kind(self) -> str:
        return str(self.record["kind"])

    def difference(self) -> str:
        """Why this file is needed although an older one of its kind exists."""
        older = sorted(self.path.parent.glob(f"{self.path.stem.rpartition('-')[0]}-*.json"), key=lambda p: p.stat().st_mtime)
        if not older:
            return "not built here yet"
        before = json.loads(older[-1].read_text(encoding="utf-8"))
        return "changed: " + ", ".join(sorted(_changes(before, json.loads(json.dumps(self.record)))))


def _changes(before: dict[str, Any], after: dict[str, Any], prefix: str = "") -> set[str]:
    out = set()
    for name in before.keys() | after.keys():
        a, b = before.get(name), after.get(name)
        if isinstance(a, dict) and isinstance(b, dict):
            out |= _changes(a, b, "" if name in ("inputs", "code") else f"{prefix}{name}.")
        elif a != b:
            out.add(prefix + name)
    return out


@dataclass(frozen=True)
class ClipFiles:
    """The files of one character performing one motion."""

    character: Character
    motion: Motion
    read_assets: bool = True  # False: use only digests already known, so that inspecting reads no large file

    @property
    def id(self) -> str:
        return f"{self.character.id}/{self.motion.id}"

    @property
    def command(self) -> str:
        """What the user does to build the recordings and the player."""
        if self.character.id in assets.known("characters") and self.motion.id in assets.known("motions"):
            return f"uv run lms prepare-clip {self.character.id} {self.motion.id}"
        return "call lms.preparation.clips.prepare_clip(character, motion), since no file describes this clip"

    @property
    def folder(self) -> Path:
        return CLIPS / self.character.id / self.motion.id

    def missing_assets(self) -> list[Path]:
        return [path for path in (self.character.path, self.motion.path) if not path.is_file()]

    @cached_property
    def _inputs(self) -> dict[str, Any]:
        """Content of the assets and the tools that read them; no machine path."""
        if missing := self.missing_assets():
            raise FileNotFoundError(f"{self.id} needs {' and '.join(map(str, missing))}; "
                                    "set the asset root with LMS_ASSETS or local.toml if it is elsewhere")
        digest = file_digest if self.read_assets else known_digest
        blender = blender_version(require_blender(resolve()))
        if blender is None:
            raise WorkspaceError("This Blender's version is unknown until `uv run lms prepare` has run it once")
        return dict(inputs=dict(model=digest(self.character.path), motion=digest(self.motion.path)),
                    binding=asdict(self.character.rig), blender=blender, mmd_tools=MMD_TOOLS_VERSION)

    def _file(self, name: str, suffix: str, kind: str, pivots: Pivots | None = None, **extra: Any) -> ClipFile:
        code = {source: hashlib.sha256((REPOSITORY / source).read_bytes()).hexdigest() for source in SOURCES[kind]}
        record = dict(kind=kind, pivots=pivots or self.motion.pivots, **self._inputs, code=code, **extra)
        if suffix == ".blend":
            record["model_file"] = self.character.file  # scenes find their textures beside the model
        text = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        key = hashlib.sha256(text.encode()).hexdigest()[:16]
        return ClipFile(self.folder / f"{name}-{key}{suffix}", record)

    @property
    def rig(self) -> ClipFile:
        """Rest rig, colliders and bone motion."""
        return self._file("rig", ".npz", "rig")

    @property
    def surface(self) -> ClipFile:
        """Skinned character mesh and its bone matrices, recorded from the player."""
        return self._file("surface", ".npz", "surface")

    @property
    def player(self) -> ClipFile:
        """Scene staged like the recordings, which plays any run simulated from them."""
        return self._file("player", ".blend", "player")

    def motion_scene(self, pivots: Pivots | None = None) -> ClipFile:
        """The motion without physics. pivots replaces the motion's own choice."""
        pivots = pivots or self.motion.pivots
        return self._file(f"motion-{pivots}", ".blend", "motion", pivots)

    def bullet_scene(self, frames: Frames | None, warmup: int, pivots: Pivots | None = None) -> ClipFile:
        """MMD Tools' rigid bodies baked by Bullet, over the whole motion if frames is None."""
        pivots = pivots or self.motion.pivots
        span = [frames.first, frames.last] if frames else "full"
        return self._file(f"bullet-{pivots}-{frames or 'full'}", ".blend", "bullet", pivots,
                          frames=span, warmup=warmup if frames else 0)

    def recording(self) -> Recording:
        """Both recordings.
        Raises FileNotFoundError, naming the command that builds them, unless both match the current inputs."""
        rig, surface = self.rig.path, self.surface.path
        if not (rig.exists() and surface.exists()):
            raise FileNotFoundError(f"{self.id} has no recordings for its current inputs; run: {self.command}")
        return Recording(rig, surface)
