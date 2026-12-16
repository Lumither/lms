"""A simulation as a value: what cloth, hair and tie are made of, what they collide with, and how time advances.

    physics.contact   what things collide with, and the queries that answer it
    physics.cloth     the lattice skirt and the mesh garment
    physics.hair      the twin tails
    physics.tie       the tie
    physics.rods      Cosserat rods, shared by hair and tie
    physics.bones     the solver that couples hair, tie and lattice skirt
    physics.presets   tested starting points

Settings import without PyTorch. The algorithms beside them do not.
"""

from lms.configuration import ConfigError
from lms.physics.composition import ContinueFrom, Physics, PlaceOnFirstPose, RampFromBindPose, Solver

__all__ = ["ConfigError", "ContinueFrom", "Physics", "PlaceOnFirstPose", "RampFromBindPose", "Solver"]
