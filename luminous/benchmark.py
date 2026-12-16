"""Run the same seeded frame through available backend pairs, including a warm-up."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "gen/Luminous-Torch/bench"


def main() -> None:
    reports: dict[str, object] = {}
    baseline: np.ndarray | None = None
    failed = False
    for device, rays in (("cpu", "embree"), ("mps", "embree"), ("mps", "metal")):
        name = f"{device}-{rays}"
        if device == "mps" and not torch.backends.mps.is_available():
            reports[name] = {"status": "skipped", "reason": "MPS unavailable"}
            continue
        dest = OUT / name
        cmd = [
            sys.executable,
            "-B",
            "-m",
            "luminous",
            "--view",
            "bust",
            "--width",
            "480",
            "--spp",
            "16",
            "--device",
            device,
            "--rays",
            rays,
            "--profile",
            "--out",
            str(dest),
        ]
        run = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=False)
        if run.returncode:
            reports[name] = {"status": "failed", "error": run.stderr[-2000:]}
            failed = True
            continue
        report = json.loads((dest / "bust.json").read_text())
        pixels = np.asarray(Image.open(dest / "bust-beauty.png"), dtype=np.float32)
        if baseline is None:
            baseline = pixels
        report.update(
            status="ok", mean_abs_rgb8=float(np.abs(pixels - baseline).mean())
        )
        reports[name] = report
    OUT.mkdir(exist_ok=True, parents=True)
    summary = json.dumps(reports, indent=2, allow_nan=False)
    (OUT / "report.json").write_text(summary + "\n")
    print(summary)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
