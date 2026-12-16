"""Physics by name, from TOML files and as name=value changes: for the command line, Blender and reproducible exports.

    uv run python -m lms.physics.files show mesh-cloth --set garment.substeps=64
    uv run python -m lms.physics.files export mesh-cloth my.toml

Files are data: they can select and set what lms.physics describes, and nothing else.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lms.configuration import ConfigError, dotted
from lms.physics.composition import SCHEMA, Physics
from lms.physics.parameters import flatten
from lms.physics.presets import BUILT_IN
from lms.workspace.files import publish_text
from lms.workspace.paths import CONFIGS


@dataclass(frozen=True)
class Resolved:
    """A configuration and who set each value last, by flat name."""

    physics: Physics
    sources: dict[str, str] = field(default_factory=dict)
    unread: tuple[str, ...] = ()  # changes made by a person that nothing in this configuration reads

    def warnings(self) -> list[str]:
        return [f"{name} has no effect with the selected models" for name in self.unread]


def names() -> list[str]:
    """Built-in presets and the user's files in configs/physics."""
    return [*BUILT_IN, *sorted(path.stem for path in (CONFIGS / "physics").glob("*.toml") if path.stem not in BUILT_IN)]


def resolve(preset: str | Path | None = None, *, character: Mapping[str, Any] | None = None, overrides: Iterable[str] = ()) -> Resolved:
    """Apply, in order: a preset name or TOML file, a character's own settings, and NAME=VALUE changes.
    Raises ConfigError for an unknown name, a bad value or parts that cannot work together."""
    if preset is None:
        values, sources = SCHEMA.to_record(Physics()), {}
    elif str(preset) in BUILT_IN:
        values = SCHEMA.to_record(BUILT_IN[str(preset)]())
        sources = dict.fromkeys(values, f"preset {preset}")
    else:
        path = _file(preset)
        own = read_toml(path)
        values, sources = SCHEMA.to_record(Physics()) | own, dict.fromkeys(own, f"file {path.name}")
    changed = _changes(overrides)
    for source, layer in (("character", _by_flat_name(character or {})), ("command line", changed)):
        values.update(layer)
        sources.update(dict.fromkeys(layer, source))
    physics = SCHEMA.from_record(values)
    used = SCHEMA.read(physics)
    return Resolved(physics, {name: sources.get(name, "default") for name in used},
                    tuple(SCHEMA.lookup(name)[0].key for name in changed if name not in used))


def resolve_changes(record: Mapping[str, Any], overrides: Iterable[str]) -> Resolved:
    """Apply NAME=VALUE changes to flat values. Raises ConfigError."""
    changed = _changes(overrides)
    physics = SCHEMA.from_record({**record, **changed})
    used = SCHEMA.read(physics)
    return Resolved(physics, dict.fromkeys(changed, "command line"), tuple(SCHEMA.lookup(name)[0].key for name in changed if name not in used))


def load(preset: str | Path) -> Physics:
    """A built-in preset by name, or a TOML file. Raises ConfigError."""
    return resolve(preset).physics


def _file(preset: str | Path) -> Path:
    path = Path(preset)
    if path.suffix == ".toml" and path.is_file():
        return path
    own = CONFIGS / "physics" / f"{preset}.toml"
    if own.is_file():
        return own
    raise ConfigError(f"No physics preset or file {str(preset)!r}; presets: {', '.join(names())}")


def _changes(overrides: Iterable[str]) -> dict[str, Any]:
    pairs = {}
    for item in overrides:
        name, equals, value = item.partition("=")
        if not equals:
            raise ConfigError(f"Override {item!r} is not name=value")
        pairs[name.strip()] = value.strip()
    return _by_flat_name(pairs)


def _by_flat_name(values: Mapping[str, Any]) -> dict[str, Any]:
    return {found.name: found.about.checked(value) for name, value in values.items() for found in SCHEMA.lookup(name)}


# ---------------------------------------------------------------------------
# TOML


def read_toml(path: Path) -> dict[str, Any]:
    """Flat values of a file. Raises ConfigError that names the file."""
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
        document.pop("meta", None)
        return _by_flat_name(dict(dotted(document)))
    except (ConfigError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"{path.name}: {error}") from None


def to_toml(physics: Physics, title: str, sources: Mapping[str, str] | None = None) -> str:
    """A file with every setting this configuration reads, with units, and where each came from if that is known."""
    record, used = SCHEMA.to_record(physics), SCHEMA.read(physics)
    lines, section = [f"# {title}", "# Units are SI unless noted; see docs/PARAMETERS.md."], ""
    for f in SCHEMA.fields:
        if f.name not in used:
            continue
        if f.section != section:
            section = f.section
            lines += ["", f"[{section}]"]
        value = record[f.name]
        text = str(value).lower() if isinstance(value, bool) else f'"{value}"' if isinstance(value, str) else repr(value)
        notes = [note for note in (f.about.unit, f"from {sources[f.name]}" if sources and sources.get(f.name, "default") != "default" else "") if note]
        lines.append(f"{f.key.rpartition('.')[2]} = {text}" + (f"  # {', '.join(notes)}" if notes else ""))
    return "\n".join(lines) + "\n"


def describe(resolved: Resolved) -> str:
    """Every value that is read: key, value, unit and source."""
    record = vars(flatten(resolved.physics))
    return "\n".join(f"{f.key:34} {record[f.name]!s:>12} {f.about.unit:7} {resolved.sources[f.name]}" for f in SCHEMA.fields if f.name in resolved.sources)


def main() -> int:
    parser = argparse.ArgumentParser(prog="lms.physics.files", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, about in (("show", "print what a preset means"), ("export", "write it as a TOML file")):
        command = commands.add_parser(name, help=about)
        command.add_argument("preset", help=f"a TOML file or one of {', '.join(names())}")
        command.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
        if name == "export":
            command.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        resolved = resolve(args.preset, overrides=args.set)
    except ConfigError as error:
        print(f"error {error}", file=sys.stderr)
        return 2
    for warning in resolved.warnings():
        print(f"warning {warning}", file=sys.stderr)
    if args.command == "show":
        print(describe(resolved))
    else:
        publish_text(args.out, to_toml(resolved.physics, f"Exported from {args.preset}", resolved.sources))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
