"""The C++ and Metal libraries: what each is made of, and whether the one on disk belongs to the current sources.

lms/preparation/native_build.py records every build in build/native/build.json.
Loading a library checks that record and never compiles: a stale library is an error, not a warning.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from importlib import metadata, util
from pathlib import Path
from typing import Any

from lms.workspace.paths import NATIVE, REPOSITORY

FOLDER = NATIVE
RECORD = FOLDER / "build.json"
REPAIR = "uv run lms prepare"

MAC = sys.platform == "darwin"
SHARED = ("-dynamiclib",) if MAC else ("-shared", "-fPIC")


@dataclass(frozen=True)
class Library:
    file: str  # in build/native
    folder: str  # of the sources, where the compiler runs
    sources: tuple[str, ...]  # compiled
    included: tuple[str, ...]  # read by the compiler or at run time
    flags: tuple[str, ...]
    purpose: str
    torch: bool = False  # links PyTorch, and works only with the installation it was built against

    @property
    def path(self) -> Path:
        return FOLDER / self.file


_SOLVER = ("-std=c++17", "-O3", "-Wall", "-Wextra")
LIBRARIES = {library.file.partition(".")[0]: library for library in (
    Library("bones.dylib", "csrc", ("bones.cpp", "contact.cpp"), ("contact.h",), _SOLVER, "hair, tie and lattice solver"),
    Library("garment.dylib", "csrc", ("garment.cpp", "contact.cpp"), ("contact.h",), _SOLVER, "garment solver"),
    Library("trace.so", "luminous/native", ("trace.cpp",), (), ("-std=c++17", "-O3", *(() if MAC else ("-pthread",))), "Embree ray queries"),
    *((Library("metal.so", "luminous/native", ("metal.mm",), ("trace.metal",),
               ("-std=c++20", "-O3", "-fobjc-arc", "-fblocks", "-mmacosx-version-min=14.0"), "Metal ray queries", torch=True),) if MAC else ()))}
SOLVERS, RENDERER = ("bones", "garment"), tuple(name for name in LIBRARIES if name not in ("bones", "garment"))


def state(name: str) -> str:
    """ "ok", "missing" or "outdated", without starting the compiler or writing anything."""
    library = LIBRARIES[name]
    if not library.path.is_file():
        return "missing"
    build = recorded().get(library.file, {})
    current = build.get("inputs") == inputs(library) and build.get("library") == digest(library.path)
    return "ok" if current else "outdated"


def require(name: str) -> Path:
    """The library, safe to load.
    Raises FileNotFoundError with the command that repairs it if it is missing or belongs to other sources."""
    found = state(name)
    if found != "ok":
        raise FileNotFoundError(f"{LIBRARIES[name].file} ({LIBRARIES[name].purpose}) is {found}; run: {REPAIR}")
    return LIBRARIES[name].path


def recorded_compiler(name: str) -> str | None:
    return recorded().get(LIBRARIES[name].file, {}).get("compiler")


def inputs(library: Library) -> dict[str, Any]:
    """What the compiled code depends on, apart from the compiler."""
    files = {name: digest(REPOSITORY / library.folder / name) for name in (*library.sources, *library.included)}
    inputs: dict[str, Any] = dict(files=files, flags=[*library.flags, *SHARED])
    if library.torch:
        # A library linked to another installation would load a second PyTorch into the process.
        inputs["torch"] = [metadata.version("torch"), str(torch_folder())] if torch_folder() else None
    return inputs


def torch_folder() -> Path | None:
    found = util.find_spec("torch")
    return Path(next(iter(found.submodule_search_locations))) if found and found.submodule_search_locations else None


def digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def recorded() -> dict[str, Any]:
    try:
        record = json.loads(RECORD.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}
