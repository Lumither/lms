"""Where the repository keeps code, build products and results. See lms/workspace/machine.py for how the roots are chosen."""

from __future__ import annotations

from lms.workspace.machine import BUILD, REPOSITORY, resolve

_workspace = resolve()

CONFIGS = REPOSITORY / "configs"
GENERATED = REPOSITORY / "gen"  # renderer output and the Studio scene
ASSETS = _workspace.assets.path
CACHE = _workspace.cache.path

# Built by lms.preparation.native_build.
NATIVE = BUILD / "native"
BONE_LIBRARY = NATIVE / "bones.dylib"
GARMENT_LIBRARY = NATIVE / "garment.dylib"

CLIPS = CACHE / "clips"  # recordings and scenes, by character and motion
SIMULATIONS = CACHE / "simulations"
FIELDS = CACHE / "fields"
MEASUREMENTS = CACHE / "measurements"

__all__ = ["ASSETS", "BONE_LIBRARY", "BUILD", "CACHE", "CLIPS", "CONFIGS", "FIELDS", "GARMENT_LIBRARY", "GENERATED", "MEASUREMENTS",
           "NATIVE", "REPOSITORY", "SIMULATIONS"]
