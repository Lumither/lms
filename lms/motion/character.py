"""Facts about the supported character that its PMX does not state: materials to collide with, skirt layout, tie length."""

from __future__ import annotations

from lms.assets import YYB_RIG

PANEL_MATERIALS = YYB_RIG.panel_materials
SKIRT_ROWS, SKIRT_COLS = YYB_RIG.skirt_rows, YYB_RIG.skirt_columns

# Japanese PMX names. Guides follow the first three rigidly; bones with the prefixes are driven by simulation.
HIPS, CHEST, HEAD = "下半身", "上半身2", "頭"
SIMULATED = ("スカート", "P_スカート", "HZ", "HA", "HB", "HC", "右H", "左H", *(f"D{k}" for k in range(1, 10)))
