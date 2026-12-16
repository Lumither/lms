"""Opens Eval the way a user does and runs one check inside.

    uv run python -m tests.blender            # every headless check
    uv run python -m tests.blender eval       # one check

`window` and `eval-window` open a real Blender window and close it again.
"""

import argparse
import sys

from lms import __main__ as command_line

KICKS = ("--frames", "4650-4850")
HEADLESS = {
    "eval": ("compare", "bone-lattice", "mesh-cloth", *KICKS, "--renderer", "solid", "--background", "--script", "tests/blender/eval_check.py"),
    "panel": ("eval", "--preset", "bone-lattice", "--renderer", "solid", "--background", "--script", "tests/blender/panel_check.py"),
    "garment": ("eval", "--preset", "mesh-cloth", "--background", "--script", "tests/blender/garment_check.py"),
    "studio": ("studio", "--background", "--script", "tests/blender/studio_check.py"),
}
WINDOW = {
    "window": ("eval", "--preset", "bone-lattice", "--script", "tests/blender/window_check.py"),
    "eval-window": ("compare", "mesh-cloth", "bone-lattice", *KICKS, "--renderer", "solid", "--at", "4817", "--overlays", "crossings", "strain",
                    "--script", "tests/blender/eval_window_check.py"),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checks", nargs="*", choices=(*HEADLESS, *WINDOW, []), metavar="CHECK", help=", ".join((*HEADLESS, *WINDOW)))
    failed = []
    for name in parser.parse_args().checks or HEADLESS:
        args = command_line.parse(list((HEADLESS | WINDOW)[name]))
        try:
            args.run(args)
        except Exception as error:  # noqa: BLE001 - the other checks still run
            print(f"{name}: {error}", file=sys.stderr)
            failed.append(name)
    print(f"blender checks: {'FAILED ' + ', '.join(failed) if failed else 'all passed'}")
    sys.exit(bool(failed))
