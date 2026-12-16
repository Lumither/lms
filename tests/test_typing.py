"""The public API as a type checker sees it."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lms.workspace.paths import REPOSITORY

FOLDER = REPOSITORY / "tests" / "typing"


def errors(*files: Path) -> dict[str, str]:
    """Pyright's errors as FILE:LINE, in a project of copies of exactly these files."""
    with tempfile.TemporaryDirectory() as folder:
        for file in files:
            shutil.copy(file, folder)
        (Path(folder) / "pyrightconfig.json").write_text(json.dumps(dict(extraPaths=[str(REPOSITORY)])), encoding="utf-8")
        done = subprocess.run((sys.executable, "-m", "pyright", "--outputjson", "--pythonpath", sys.executable, "--project", folder),
                              cwd=REPOSITORY, capture_output=True, text=True)
    report = json.loads(done.stdout)
    if report["summary"]["filesAnalyzed"] != len(files):
        raise AssertionError(f"Pyright analysed {report['summary']['filesAnalyzed']} of {len(files)} files")
    return {f"{Path(d['file']).name}:{d['range']['start']['line'] + 1}": d["message"].splitlines()[0]
            for d in report["generalDiagnostics"] if d["severity"] == "error"}


class PublicTypes(unittest.TestCase):
    def test_experiments_need_no_casts(self) -> None:
        self.assertEqual(errors(FOLDER / "accepted.py", *(REPOSITORY / "experiments").glob("*.py")), {})

    def test_the_guide_is_correct_python(self) -> None:
        guide = (REPOSITORY / "docs" / "experiment-api.md").read_text(encoding="utf-8")
        blocks = re.findall(r"^```python\n(.*?)^```", guide, re.DOTALL | re.MULTILINE)
        self.assertGreater(len(blocks), 4)
        with tempfile.TemporaryDirectory() as folder:
            files = []
            for number, block in enumerate(blocks):
                files.append(Path(folder) / f"block{number}.py")
                # A block may go on with the physics of the one before it.
                begun = "from lms.physics.presets import soft\nphysics = soft()\n" if "physics" in block and "physics = " not in block else ""
                files[-1].write_text(begun + block, encoding="utf-8")
            self.assertEqual(errors(*files), {})

    def test_every_marked_mistake_is_found(self) -> None:
        source = (FOLDER / "rejected.py").read_text(encoding="utf-8").splitlines()
        marked = {f"rejected.py:{number}" for number, line in enumerate(source, 1) if "# wrong:" in line}
        found = errors(FOLDER / "rejected.py")
        self.assertEqual(found.keys(), marked, found.keys() ^ marked)


if __name__ == "__main__":
    unittest.main()
