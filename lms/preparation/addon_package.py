"""Packs the Luminous add-on for installation in the user's own Blender. It stays linked to this checkout and its Python."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

from lms.workspace.files import pending
from lms.workspace.paths import BUILD, REPOSITORY

ADDON = REPOSITORY / "studio" / "luminous_studio"


def package(out: Path = BUILD / "luminous_studio.zip") -> Path:
    """Write the ZIP with the project's interpreter, which the installed add-on will start.
    Raises SyntaxError if a source does not compile."""
    sources = {path.name: path for path in sorted(ADDON.glob("*.py"))}
    # Blender has no access to the checkout's packages until a worker runs, so these two travel along.
    sources |= {"settings.py": REPOSITORY / "luminous" / "config.py", "yyb.py": REPOSITORY / "luminous" / "yyb.py"}
    with pending(out) as temporary, zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in sources.items():
            compile(path.read_bytes(), str(path), "exec")
            archive.write(path, f"{ADDON.name}/{name}")
        archive.writestr(f"{ADDON.name}/runtime.json", json.dumps(dict(root=str(REPOSITORY), python=sys.executable), indent=2))
    return out
