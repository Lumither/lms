"""Measurements.

crossings.py reads finished runs and recordings: where rendered garment, thighs and layers pass through each other.
frame_inspection.py measures one frame for Blender, as a program of its own.
What can only be measured while a solver exists is in lms/physics/bones/diagnostics.py; a bake stores it.
"""

from lms.metrics.crossings import PARTS, TOUCH, Crossings, EdgeHits, Report, edge_hits, layer_crossings, thigh_crossings

__all__ = ["PARTS", "TOUCH", "Crossings", "EdgeHits", "Report", "edge_hits", "layer_crossings", "thigh_crossings"]
