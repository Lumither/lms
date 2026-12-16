"""Building blocks of typed settings: immutable, checked when built, and described once beside their field.

    @dataclass(frozen=True, kw_only=True)
    class Panels(Configuration):
        drag: float = setting(4.0, "panel_drag", "panels.drag", "Air drag: velocity decay rate", "1/s", 0, 100)

The description drives validation, TOML files, the command line, the Blender panel and docs/PARAMETERS.md.
Standard library only, so that Blender can import it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Protocol


class ConfigError(ValueError):
    """A setting that cannot be used, with the name a person would look for."""


class _Replaceable[**P, T](Protocol):
    def __replace__(self, *args: P.args, **kwargs: P.kwargs) -> T: ...


class Configuration:
    """Base of every settings class."""

    @property
    def replace[**P, T](self: _Replaceable[P, T]) -> Callable[P, T]:
        """A checked copy with other values: `garment.replace(substeps=64)`.

        Unlike dataclasses.replace, editors and type checkers know its arguments."""
        return self.__replace__

    def __post_init__(self) -> None:
        for f in fields(self):  # type: ignore[arg-type] - subclasses are dataclasses
            about, value = f.metadata["about"], getattr(self, f.name)
            if isinstance(about, Setting):
                object.__setattr__(self, f.name, about.checked(value, type(self).__name__))
            elif isinstance(about, Choice):
                about.name_of(value)
            elif type(value) is not type(about.default):
                raise ConfigError(f"{type(self).__name__}.{f.name}: expected {type(about.default).__name__}, got {type(value).__name__}")


@dataclass(frozen=True)
class Setting:
    """One number, switch or name."""

    flat: str  # name in the solvers' record and in stored runs; {part} stands for the fabric's layer
    key: str  # name in TOML files and on the command line
    doc: str
    kind: type  # bool, int, float or str
    unit: str = ""
    low: float | None = None
    high: float | None = None
    choices: tuple[str, ...] = ()
    rebuilds_guides: bool = False  # changes the structure, not only numbers
    advanced: bool = False  # hidden in the Blender panel until asked for
    scale: float = 1.0  # the panel shows value * scale in `shown_unit`, which keeps tiny values editable
    shown_unit: str = ""
    needs: Callable[[Any], bool] | None = None  # whether anything reads it in a Physics; None if its owner always does

    def checked(self, value: Any, owner: str = "") -> Any:
        """The value in its own type. Text is accepted for numbers and switches, as from a command line.
        Raises ConfigError."""
        name = f"{self.key} ({owner + '.' if owner else ''}{self.flat})"
        try:
            value = _CONVERT[self.kind](value)
        except (TypeError, ValueError):
            raise ConfigError(f"{name}: expected {_EXPECTED[self.kind]}, got {value!r}") from None
        if self.choices and value not in self.choices:
            raise ConfigError(f"{name}: {value!r} is not one of {', '.join(self.choices)}")
        if self.low is not None and value < self.low or self.high is not None and value > self.high:
            raise ConfigError(f"{name}: {value} is outside {self.low} .. {self.high} {self.unit}".rstrip())
        return value


@dataclass(frozen=True)
class Choice:
    """A place for one of several settings classes, such as the hair model."""

    flat: str
    key: str
    doc: str
    options: Mapping[str, type[Configuration]]  # by the name that files and stored runs use
    unused: str  # name recorded while the whole place is empty or never read
    switch: tuple[str, str, str] | None = None  # flat name, key and description of the on/off setting, if None is allowed
    none: str | None = None  # the name that stands for None, where there is no separate switch
    rebuilds_guides: bool = True

    def name_of(self, value: Configuration | None) -> str:
        """Raises ConfigError for a class that does not belong here."""
        if value is None and (self.none is not None or self.switch):
            return self.none or self.unused
        for name, option in self.options.items():
            if type(value) is option:
                return name
        where = self.key or (self.switch[1] if self.switch else "")
        raise ConfigError(f"{where}: expected {' or '.join(o.__name__ for o in self.options.values())}, got {type(value).__name__}")


@dataclass(frozen=True)
class Group:
    """Settings that are always present."""

    default: Configuration
    part: str  # fills {part} in the names of its settings


def setting(default: Any, flat: str, key: str, doc: str, unit: str = "", low: float | None = None, high: float | None = None, *,
            choices: tuple[str, ...] = (), rebuilds_guides: bool = False, advanced: bool = False, scale: float = 1.0, shown_unit: str = "",
            needs: Callable[[Any], bool] | None = None) -> Any:
    """A dataclass field with its description."""
    return field(default=default, metadata={"about": Setting(flat, key, doc, type(default), unit, low, high, choices, rebuilds_guides,
                                                             advanced, scale, shown_unit, needs)})


def required(flat: str, key: str, doc: str, unit: str = "", low: float | None = None, high: float | None = None, *, advanced: bool = False,
             scale: float = 1.0, shown_unit: str = "") -> Any:
    """A number that has no general default."""
    return field(metadata={"about": Setting(flat, key, doc, float, unit, low, high, (), False, advanced, scale, shown_unit)})


def choice(default: Configuration | None, about: Choice) -> Any:
    return field(default=default, metadata={"about": about})


def group(default: Configuration, part: str = "") -> Any:
    return field(default=default, metadata={"about": Group(default, part)})


# ---------------------------------------------------------------------------
# Conversion of single values


_SWITCH = {"1": True, "true": True, "yes": True, "on": True, "0": False, "false": False, "no": False, "off": False}


def _switch(value: Any) -> bool:
    state = _SWITCH.get(value.strip().lower()) if isinstance(value, str) else value
    if state not in (0, 1):  # None for unknown text
        raise ValueError
    return bool(state)


def _whole(value: Any) -> int:
    if isinstance(value, bool) or isinstance(value, float) and value != int(value) or isinstance(value, str) and "." in value:
        raise ValueError
    return int(value)


def _number(value: Any) -> float:
    number = float(value)
    if isinstance(value, bool) or number != number:
        raise ValueError
    return number


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError
    return str(value)


_CONVERT: dict[type, Callable[[Any], Any]] = {bool: _switch, int: _whole, float: _number, str: _text}
_EXPECTED = {bool: "true or false", int: "an integer", float: "a number", str: "a name"}


def dotted(table: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Nested tables as `section.key` and value."""
    for key, value in table.items():
        if isinstance(value, Mapping):
            yield from dotted(value, f"{prefix}{key}.")
        else:
            yield prefix + key, value
