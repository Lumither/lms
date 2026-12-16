"""The character's materials, textures and static pose for Luminous, named by what they are made from.

A changed texture, model or exporter asks for a new file. Motions and simulations play no part.

    python -m lms.preparation.materials     # print the current asset, or fail with the command that makes it
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lms.assets import Character, YYB10th
from lms.workspace.digests import file_digest, known_digest
from lms.workspace.files import pending, publish_text
from lms.workspace.paths import CACHE, REPOSITORY

SOURCES = ("luminous/character_asset.py", "luminous/pmx.py", "luminous/yyb.py")


def wanted(character: Character) -> tuple[Path, dict[str, Any]]:
    """Where the asset for the current inputs belongs, and the inputs that name it. Reads them, builds nothing.
    Raises FileNotFoundError for missing files and ValueError for another model."""
    from luminous.character_asset import used_textures
    from luminous.pmx import read_pmx

    model = character.path
    if not model.is_file():
        raise FileNotFoundError(f"{character.id} needs {model}; set the asset root with LMS_ASSETS or local.toml if it is elsewhere")
    textures = used_textures(read_pmx(model))
    if missing := [name for name in textures if not (model.parent / name).is_file()]:
        raise FileNotFoundError(f"{character.id} lacks the textures {', '.join(missing)} beside {model}")
    record = dict(model=file_digest(model), textures={name: file_digest(model.parent / name) for name in textures},
                  code=_code_digests())
    key = hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    return CACHE / "render" / character.id / f"{key}.glb", record


def status(character: Character) -> str:
    """ "ok", "missing" or "unknown", from digests found earlier. Reads neither model nor textures."""
    model = character.path
    states = {"missing"}
    for path in (CACHE / "render" / character.id).glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["code"] != _code_digests() or not path.with_suffix(".glb").exists():
            continue
        files = {model: record["model"]} | {model.parent / name: digest for name, digest in record["textures"].items()}
        found = [known_digest(file) if file.is_file() else "" for file in files]
        states.add("unknown" if None in found else "ok" if found == list(files.values()) else "missing")
    return next(state for state in ("ok", "unknown", "missing") if state in states)


def _code_digests() -> dict[str, str]:
    return {source: hashlib.sha256((REPOSITORY / source).read_bytes()).hexdigest() for source in SOURCES}


def prepare(character: Character = YYB10th, log: Callable[[str], None] = print) -> Path:
    """Write the asset unless it exists for the current inputs. Takes about a second and starts no other program."""
    from luminous.character_asset import write_character

    path, record = wanted(character)
    if path.exists():
        log(f"materials reused   {path}")
        return path
    with pending(path) as out:
        write_character(character.path, out)
        publish_text(path.with_suffix(".json"), json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False))
    log(f"materials built    {path}")
    return path


def require(character: Character = YYB10th) -> Path:
    """The asset for the current inputs.
    Raises FileNotFoundError with the command that makes it if it is missing or an input has changed."""
    path, _ = wanted(character)
    if not path.exists():
        raise FileNotFoundError(f"The materials of {character.id} are not prepared for its current files; run: {command(character)}")
    return path


def command(character: Character) -> str:
    return f"uv run lms prepare-character {character.id}"


def main() -> int:
    try:
        print(require())
    except (OSError, ValueError) as error:
        print(f"error {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
