"""Runs one lms.blender module in Blender: `Blender [--background] --python lms/blender/entry.py -- MODULE ARGUMENTS`.

Blender starts its own Python without the repository on its path.
This script adds it, for this process only, and calls the module's main(arguments).
"""

import importlib
import sys
from pathlib import Path

REPOSITORY = str(Path(__file__).resolve().parents[2])
if REPOSITORY not in sys.path:
    sys.path.append(REPOSITORY)

if __name__ == "__main__":
    module, *arguments = sys.argv[sys.argv.index("--") + 1 :]
    try:
        code = importlib.import_module(f"lms.blender.{module}").main(arguments)
    except (OSError, ValueError) as error:  # a request that cannot be met, as opposed to a defect
        print(f"error {error}", file=sys.stderr, flush=True)
        code = 2
    if code:
        sys.exit(code)
