"""Compiles the C++ and Metal libraries that lms/workspace/native_libraries.py describes.

    uv run python -m lms.preparation.native_build     # compile what is missing or outdated
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from lms.workspace import native_libraries as libraries
from lms.workspace.files import publish_text
from lms.workspace.native_libraries import Library
from lms.workspace.paths import REPOSITORY


def compiler() -> str:
    """Version of the compiler that CXX or PATH selects. Raises RuntimeError without one."""
    try:
        done = subprocess.run([*_compiler_command(), "--version"], capture_output=True, text=True)
    except OSError as error:
        raise RuntimeError(f"No C++ compiler: {error}") from None
    if done.returncode:
        raise RuntimeError(f"The C++ compiler does not run: {done.stderr.strip()[-200:]}")
    return " ".join(line for line in done.stdout.splitlines() if not line.startswith("InstalledDir"))


def build(name: str) -> bool:
    """Compile the library if it is missing, outdated, or made by another compiler. Returns whether there was work to do.

    The old file stays until the new one is complete, and a program that has it loaded keeps it.
    Raises CalledProcessError if the compiler refuses."""
    library, version = libraries.LIBRARIES[name], compiler()
    if libraries.state(name) == "ok" and libraries.recorded_compiler(name) == version:
        return False
    inputs = libraries.inputs(library)  # read before compiling, so that an edit made meanwhile leaves the library outdated
    libraries.FOLDER.mkdir(parents=True, exist_ok=True)
    # The file name inside the library is part of its digest, so it is linked under its final name in a folder of its own.
    with tempfile.TemporaryDirectory(prefix=".build-", dir=libraries.FOLDER) as folder:
        out = Path(folder) / library.file
        subprocess.run(_command(library, out), cwd=REPOSITORY / library.folder, check=True)
        os.replace(out, library.path)
    record = libraries.recorded() | {library.file: dict(inputs=inputs, compiler=version, library=libraries.digest(library.path))}
    publish_text(libraries.RECORD, json.dumps(record, indent=1, sort_keys=True))
    return True


def _compiler_command() -> list[str]:
    return shlex.split(os.environ.get("CXX", "c++"))


def _command(library: Library, out: Path) -> list[str]:
    command = [*_compiler_command(), *library.flags, *libraries.SHARED, *(("-install_name", f"@rpath/{library.file}") if libraries.MAC else ())]
    if library.torch:
        torch = libraries.torch_folder()
        if torch is None:
            raise RuntimeError("PyTorch is not installed in this environment")
        command += ["-isystem", f"{torch}/include", f"-L{torch}/lib", f"-Wl,-rpath,{torch}/lib"]
    command += [*library.sources, "-o", str(out)]
    if library.torch:
        command += ["-ltorch_cpu", "-lc10", "-framework", "Metal", "-framework", "Foundation"]
    return command if libraries.MAC else [*command, "-ldl"]


def main() -> int:
    for name, library in libraries.LIBRARIES.items():
        print(f"{library.file:14} {'built' if build(name) else 'unchanged'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
