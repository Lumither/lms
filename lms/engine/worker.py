"""Bakes in its own process for the Blender panel: `python -m lms.engine.worker RIG_RECORDING --preset FILE ...`.

Prints one line per event: `progress K N`, `warning ...`, `log ...`, `cache PATH`.
Exits with 2 and a line starting with `error` when the request is invalid.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(prog="lms.engine.worker")
    parser.add_argument("rig_recording", type=Path)
    parser.add_argument("--surface", type=Path, help="character surface recording")
    parser.add_argument("--preset", required=True, help="preset name or TOML file")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--frames", required=True, help="simulated FIRST-LAST, inclusive")
    parser.add_argument("--summarize-from", type=int, help="first frame of the stored summary, after the warm-up")
    args = parser.parse_args()

    from lms.configuration import ConfigError
    from lms.engine.bake import bake
    from lms.frames import Frames
    from lms.motion.recording import Recording
    from lms.physics.files import resolve

    try:
        settings = resolve(args.preset, overrides=args.set)
    except ConfigError as error:
        print(f"error {error}", flush=True)
        return 2
    bake(settings.physics, Recording(args.rig_recording, args.surface), Frames.parse(args.frames),
         summarize_from=args.summarize_from, sources=settings.sources, log=lambda line: print(line, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
