"""Names every setting reachable from a configuration class, and converts between typed values and a flat record.

A setting that the chosen parts never read always has its default in the record,
so that equal simulations have equal records, however they were described.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from functools import cached_property
from typing import Any

from lms.configuration import Choice, ConfigError, Configuration, Group, Setting


@dataclass(frozen=True)
class Field:
    """One setting of any model, for tables, panels and files."""

    about: Setting
    name: str  # flat
    key: str  # dotted, as in files
    default: Any
    owner: str  # class it belongs to, or the place it selects for
    doc: str = field(repr=False)

    @property
    def section(self) -> str:
        return self.key.rpartition(".")[0]


class Schema[T: Configuration]:
    """Everything derived from the descriptions beside the fields of `root` and the classes it is composed of."""

    def __init__(self, root: type[T], sections: tuple[str, ...], old_names: Mapping[str, tuple[str, ...]]) -> None:
        """sections is the order for people; old_names are earlier names with the flat ones they stand for."""
        self.root, self.sections, self.old_names = root, sections, old_names

    @cached_property
    def fields(self) -> tuple[Field, ...]:
        found = {f.name: f for f in _describe(self.root)}  # classes of one family share inherited settings, which appear once
        return tuple(sorted(found.values(), key=lambda f: self.sections.index(f.section)))

    @cached_property
    def by_name(self) -> dict[str, Field]:
        return {f.name: f for f in self.fields}

    @cached_property
    def by_key(self) -> dict[str, Field]:
        return {f.key: f for f in self.fields}

    @cached_property
    def defaults(self) -> dict[str, Any]:
        return {f.name: f.default for f in self.fields}

    def lookup(self, name: str) -> list[Field]:
        """The settings a flat, dotted or older name stands for. Raises ConfigError with the closest names."""
        if found := self.by_name.get(name) or self.by_key.get(name):
            return [found]
        if name in self.old_names:
            return [self.by_name[n] for n in self.old_names[name]]
        near = difflib.get_close_matches(name, [*self.by_name, *self.by_key], n=3)
        raise ConfigError(f"Unknown physics parameter {name!r}" + (f"; did you mean {', '.join(near)}?" if near else ""))

    def to_record(self, value: T) -> dict[str, Any]:
        """Every setting by flat name, the same for equal simulations."""
        return self.defaults | {name: entry for name, entry, read in _entries(value, value) if read}

    def read(self, value: T) -> set[str]:
        """Flat names of everything this configuration reads."""
        return {name for name, _, read in _entries(value, value) if read}

    def from_record(self, record: Mapping[str, Any]) -> T:
        """The configuration that flat values describe. Names left out have their defaults, and unread ones are dropped.
        Raises ConfigError for an unknown name, a bad value, or parts that cannot work together."""
        if unknown := sorted(record.keys() - self.by_name.keys()):
            raise ConfigError(f"Unknown physics parameters {', '.join(unknown)}")
        complete = self.defaults | {name: self.by_name[name].about.checked(value) for name, value in record.items()}
        # What is read depends only on which parts are present, and that does not depend on the unread values.
        bare = _build(self.root, complete | {f.name: f.default for f in self.fields if f.about.needs is not None})
        used = self.read(bare)
        return _build(self.root, {name: complete[name] if name in used else self.defaults[name] for name in complete})

    def difference(self, a: T, b: T, *, units: bool = False) -> list[str]:
        """Readable changes from a to b, by key.

        Settings that disappear with a part or model are implied by its own line.
        Those that appear are listed as `unused -> value` unless they have their default."""
        before, after, had, has = self.to_record(a), self.to_record(b), self.read(a), self.read(b)
        return [f"{f.key}: {repr(before[f.name]) if f.name in had else 'unused'} -> {after[f.name]!r}"
                + (f" {f.about.unit}" if units and f.about.unit else "")
                for f in self.fields if f.name in has and before[f.name] != after[f.name]]


def _entries(part: Configuration, whole: Configuration, layer: str = "") -> Iterator[tuple[str, Any, bool]]:
    """Flat name, value and whether anything reads it, for every setting present in `part`."""
    for f in fields(part):  # type: ignore[arg-type]
        about, value = f.metadata["about"], getattr(part, f.name)
        if isinstance(about, Setting):
            yield about.flat.format(part=layer), value, about.needs is None or about.needs(whole)
        elif isinstance(about, Group):
            yield from _entries(value, whole, about.part)
        else:
            if about.switch:
                yield about.switch[0], value is not None, True
            if about.flat and (value is not None or about.none is not None):
                yield about.flat, about.name_of(value), True
            if value is not None:
                yield from _entries(value, whole)


def _describe(cls: type[Configuration], example: Configuration | None = None, layer: str = "") -> Iterator[Field]:
    """Walk a class and every class that can take a place in it."""
    for f in fields(cls):  # type: ignore[arg-type]
        about = f.metadata["about"]
        default = getattr(example, f.name) if example is not None else f.default
        if isinstance(about, Setting):
            yield Field(about, about.flat.format(part=layer), about.key.format(part=layer), default, cls.__name__, about.doc.format(part=layer))
        elif isinstance(about, Group):
            yield from _describe(type(about.default), about.default, about.part)
        else:
            if about.switch:
                name, key, doc = about.switch
                yield Field(Setting(name, key, doc, bool, rebuilds_guides=True), name, key, default is not None, f"{cls.__name__}.{f.name}", doc)
            if about.flat:
                names = (*about.options, *((about.none,) if about.none is not None else ()))
                yield Field(Setting(about.flat, about.key, about.doc, str, choices=names, rebuilds_guides=about.rebuilds_guides), about.flat, about.key,
                            about.unused, f"{cls.__name__}.{f.name}", about.doc)
            for option in about.options.values():
                yield from _describe(option)


def _build(cls: type[Any], values: Mapping[str, Any], layer: str = "") -> Any:
    arguments: dict[str, Any] = {}
    for f in fields(cls):
        about = f.metadata["about"]
        if isinstance(about, Setting):
            arguments[f.name] = values[about.flat.format(part=layer)]
        elif isinstance(about, Group):
            arguments[f.name] = _build(type(about.default), values, about.part)
        else:
            arguments[f.name] = _chosen(about, values)
    return cls(**arguments)


def _chosen(about: Choice, values: Mapping[str, Any]) -> Configuration | None:
    if about.switch and not values[about.switch[0]]:
        return None
    name = values[about.flat] if about.flat else next(iter(about.options))
    if name == about.none:
        return None
    if name not in about.options:
        raise ConfigError(f"{about.key}: {name!r} is not one of {', '.join(about.options)}")
    return _build(about.options[name], values)
