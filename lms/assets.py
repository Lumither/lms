"""Characters and motions as values.

    from lms.assets import Motion, YYB10th

    spin = Motion(id="spin", name="Spin test", file="My dance/spin.vmd", windows={"turn": Frames(120, 180)})
    clip = Clip.open(character=YYB10th, motion=spin)

Files are named relative to the asset root, which each machine chooses (lms/workspace/machine.py).
An `id` names folders, command-line arguments and saved notes; a `name` is only for people.
Importing this module reads no asset.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from lms.configuration import ConfigError, dotted
from lms.frames import Frames
from lms.workspace.paths import ASSETS, CONFIGS


class Pivots(StrEnum):
    """Where the torso turns."""

    ALIGNED = "aligned"  # about the lower body, as motions made for another model ask
    STOCK = "stock"  # as the PMX has it


class YYBBone(StrEnum):
    """Often used bones of YYB 10th, by the names the PMX gives them. Any other PMX name works as plain text."""

    CENTER = "センター"
    HIPS = "下半身"
    CHEST = "上半身2"
    HEAD = "頭"
    LEFT_THIGH = "左足"
    RIGHT_THIGH = "右足"
    LEFT_KNEE = "左ひざ"
    RIGHT_KNEE = "右ひざ"
    LEFT_ANKLE = "左足首"
    RIGHT_ANKLE = "右足首"


@dataclass(frozen=True, kw_only=True)
class RigBinding:
    """Facts about a PMX that the guide construction relies on. They must match its bones and materials."""

    skirt_rows: int  # スカート_<row>_<col>; the last row holds end markers without weights or rigid bodies
    skirt_columns: int
    panel_materials: tuple[str, ...]  # transparent layers whose skirt weights move to the P_ panel bones
    tie_bones: int  # D1 to this; the last is an end marker without weights or rigid body
    collision_materials: tuple[str, ...]
    sleeve_materials: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class Character:
    """A PMX model. Simulation supports only the rig of YYB10th; others are refused."""

    id: str
    name: str
    file: str  # PMX, relative to the asset root
    rig: RigBinding
    physics: Mapping[str, Any] = field(default_factory=dict, hash=False)  # its own settings by dotted key, for a clip.adapt()

    def __post_init__(self) -> None:
        _check_id(self.id)
        _check_file(self.file, ".pmx", self.id)
        object.__setattr__(self, "physics", MappingProxyType(dict(self.physics)))
        if self.rig != YYB_RIG:
            raise ConfigError(f"{self.id}: this rig is not supported; guides, tie and skirt are constructed for that of YYB 10th")

    @property
    def path(self) -> Path:
        return ASSETS / self.file


@dataclass(frozen=True, kw_only=True)
class Motion:
    """A VMD motion, which MMD plays at 30 frames per second from frame 0."""

    id: str
    name: str
    file: str  # VMD, relative to the asset root
    pivots: Pivots = Pivots.STOCK
    windows: Mapping[str, Frames] = field(default_factory=dict, hash=False)  # review ranges worth a name

    def __post_init__(self) -> None:
        _check_id(self.id)
        _check_file(self.file, ".vmd", self.id)
        object.__setattr__(self, "pivots", _pivots(self.pivots, self.id))
        object.__setattr__(self, "windows", MappingProxyType(dict(self.windows)))

    @property
    def path(self) -> Path:
        return ASSETS / self.file

    def frames(self, text: str) -> Frames:
        """A named window, or FIRST-LAST. Raises ValueError."""
        if text in self.windows:
            return self.windows[text]
        try:
            return Frames.parse(text)
        except ValueError:
            raise ValueError(f"{text!r} is neither FIRST-LAST nor a window of {self.id}: {', '.join(self.windows) or 'it names none'}") from None


def _rig(values: dict[str, Any]) -> RigBinding:
    """From JSON or TOML, where tuples are lists. Raises TypeError for missing or unknown names."""
    plain: dict[str, Any] = {key: tuple(value) if isinstance(value, list) else value for key, value in values.items()}
    return RigBinding(**plain)


def _check_id(text: str) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", text):
        raise ConfigError(f"{text!r} cannot be an id; use lower-case letters, digits, '.', '_' and '-'")


def _check_file(text: str, suffix: str, owner: str) -> None:
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or path.suffix.lower() != suffix:
        raise ConfigError(f"{owner}: {text!r} must be a {suffix} file named relative to the asset root")


def _pivots(value: str, owner: str) -> Pivots:
    try:
        return Pivots(value)
    except ValueError:
        raise ConfigError(f"{owner}: pivots must be {' or '.join(Pivots)}, not {value!r}") from None


# ---------------------------------------------------------------------------
# Built in

YYB_RIG = RigBinding(
    skirt_rows=7,
    skirt_columns=18,
    panel_materials=("q201", "q202", "q302"),
    tie_bones=9,
    collision_materials=("body01", "q01", "C04", "C05", "C06", "C07", "C03", "C01", "C02", "q04"),
    sleeve_materials=("C05", "C06", "C07"),
)
YYB10th = Character(id="yyb-10th", name="YYB Hatsune Miku 10th v1.02", file="YYB Hatsune Miku_10th/YYB Hatsune Miku_10th_v1.02.pmx", rig=YYB_RIG)
PatchworkStaccato = Motion(
    id="patchwork-staccato",
    name="Patchwork Staccato 2020 REMAKE",
    file="Patchwork Staccato 2020 REMAKE/mmd_PatchworkStaccato2020REMAKE_motion.vmd",
    pivots=Pivots.ALIGNED,  # its READ ME asks for it
    windows={"turn": Frames(677, 736), "foot": Frames(2576, 2635)},
)

# ---------------------------------------------------------------------------
# By id, for the command line and Blender; the user's own files are configs/characters/ID.toml and configs/motions/ID.toml


def character(id: str) -> Character:
    """Raises ConfigError for an unknown id or a file that does not describe a supported character."""
    if id == YYB10th.id:
        return YYB10th
    table = _read("characters", id, required=("model",), optional=("name", "binding", "physics"))

    try:
        rig = _rig(table["binding"]) if "binding" in table else YYB_RIG
        return Character(id=id, name=table.get("name", id), file=table["model"], rig=rig, physics=dict(dotted(table.get("physics", {}))))
    except (TypeError, ConfigError) as error:
        raise ConfigError(f"characters/{id}.toml: {error}") from None


def motion(id: str) -> Motion:
    """Raises ConfigError for an unknown id or a malformed file."""
    if id == PatchworkStaccato.id:
        return PatchworkStaccato
    table = _read("motions", id, required=("motion",), optional=("name", "pivots", "windows"))
    try:
        windows = {name: Frames.parse(text) for name, text in table.get("windows", {}).items()}
        return Motion(id=id, name=table.get("name", id), file=table["motion"], pivots=table.get("pivots", Pivots.STOCK), windows=windows)
    except ValueError as error:
        raise ConfigError(f"motions/{id}.toml: {error}") from None


def known(kind: str) -> list[str]:
    """Ids of every "characters" or "motions" that can be used by name."""
    built_in = {"characters": YYB10th.id, "motions": PatchworkStaccato.id}[kind]
    return [built_in, *sorted(path.stem for path in (CONFIGS / kind).glob("*.toml") if path.stem != built_in)]


def _read(kind: str, id: str, required: tuple[str, ...], optional: tuple[str, ...]) -> dict[str, Any]:
    path = CONFIGS / kind / f"{id}.toml"
    if not path.is_file():
        raise ConfigError(f"No {kind[:-1]} {id!r}; known: {', '.join(known(kind))}")
    try:
        table = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{kind}/{id}.toml: {error}") from None
    missing, unknown = sorted(set(required) - set(table)), sorted(set(table) - {*required, *optional})
    if missing or unknown:
        raise ConfigError(f"{kind}/{id}.toml: " + "; ".join(
            f"{what} {', '.join(keys)}" for what, keys in (("missing", missing), ("unknown", unknown)) if keys))
    return table


# ---------------------------------------------------------------------------
# Across processes


def to_json(character: Character, motion: Motion) -> str:
    """Both definitions as data, so that another process needs neither files nor registered names."""
    return json.dumps(dict(
        character=dict(id=character.id, name=character.name, file=character.file, rig=asdict(character.rig), physics=dict(character.physics)),
        motion=dict(id=motion.id, name=motion.name, file=motion.file, pivots=motion.pivots,
                    windows={name: [frames.first, frames.last] for name, frames in motion.windows.items()})), ensure_ascii=False)


def from_json(text: str) -> tuple[Character, Motion]:
    """Raises ConfigError for data that does not describe a character and a motion."""
    try:
        data = json.loads(text)
        model, dance = data["character"], data["motion"]
        rig = _rig(model.pop("rig"))
        windows = {name: Frames(first, last) for name, (first, last) in dance.pop("windows").items()}
        return Character(rig=rig, **model), Motion(windows=windows, **dance)
    except (KeyError, TypeError, ValueError) as error:
        raise ConfigError(f"Not a description of a clip: {error}") from None
