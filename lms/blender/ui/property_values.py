"""Conversion between Physics and the panel's property values, which use display units. No Blender needed."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from lms.physics import Physics
from lms.physics.composition import SCHEMA
from lms.physics.schema import Field


def to_ui(physics: Physics) -> dict[str, Any]:
    """Property values by flat name; settings that are not read show their defaults."""
    record = SCHEMA.to_record(physics)
    return {f.name: record[f.name] * f.about.scale if f.about.kind is float else record[f.name] for f in SCHEMA.fields}


def from_ui(values: Mapping[str, Any]) -> Physics:
    """Raises ConfigError for models that cannot work together.

    Blender stores single precision. Six significant digits remove its noise (0.30000001192 is 0.3)
    and keep every value a preset can sensibly hold."""
    return SCHEMA.from_record({f.name: float(f"{values[f.name] / f.about.scale:.6g}") if f.about.kind is float else values[f.name] for f in SCHEMA.fields})


def precision(f: Field) -> int:
    """Decimal places that keep the default, and a tenth of it, visible in display units."""
    shown = abs(f.default * f.about.scale) if f.about.kind is float else 1.0
    return 3 if shown == 0 else int(min(6, max(2, 2 - math.floor(math.log10(shown)))))
