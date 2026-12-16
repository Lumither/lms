"""Offline rendering entry point, with no Blender or GUI imports."""

import argparse
import base64
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from lms.preparation import materials

from .backend import TimedQuery, select, sync
from .config import DEFAULT, PRESETS, Settings
from .device import choose
from .renderer import Film, display, lighting, render
from .scene import Scene
from .shading import Studio

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "gen/Luminous-Torch"


class Options(argparse.Namespace):
    scene: Path | None
    out: Path
    view: str
    width: int
    spp: int | None
    seed: int | None
    config: Path | None
    export_config: Path | None
    preset: str | None
    threads: int
    batch: int
    device: str
    rays: str
    profile: bool
    linear: bool


def save(path: Path, image: Tensor) -> None:
    if not torch.isfinite(image).all():
        raise ValueError(f"Non-finite pixels in {path}")
    pixels = (image.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    Image.fromarray(pixels).save(path)


def write_linear(
    output: Path,
    name: str,
    direct: Tensor,
    bounce: Tensor,
    raw: Tensor,
    settings: Settings,
) -> None:
    """Full-precision layers for research, plus a compact offline viewer preview."""
    np.savez(
        output / f"{name}-linear.npz",
        direct=direct.cpu().numpy(),
        bounce=bounce.cpu().numpy(),
        raw_bounce=raw.cpu().numpy(),
    )
    h, w = direct.shape[:2]
    width = min(640, w)
    height = round(h * width / w)
    rgb = torch.cat((direct, bounce), dim=2).cpu().permute(2, 0, 1)
    preview = torch.nn.functional.interpolate(
        rgb[None], size=(height, width), mode="area"
    )
    # Interleaved RGB + RGB, linear unsigned Q4.12, little-endian.
    data = (
        (preview[0].permute(1, 2, 0) * 4096)
        .round()
        .clamp(0, 65535)
        .numpy()
        .astype("<u2")
    )
    frame = {
        "width": width,
        "height": height,
        "knee": settings.shoulder,
        "exposure": settings.exposure,
        "saturation": settings.saturation,
        "gain": settings.bounce,
        "data": base64.b64encode(data.tobytes()).decode("ascii"),
    }
    # A classic script works over file:// without a local HTTP server.
    (output / f"{name}-light.js").write_text(
        f"lightFrames[{json.dumps(name)}] = {json.dumps(frame)};\n"
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        type=Path,
        help="Character asset to render instead of the prepared one, such as an old M12-Still.glb",
    )
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--view", choices=["full", "portrait", "bust"], default="full")
    parser.add_argument("--width", type=int, default=480)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--config", type=Path, help="Load a Blender-compatible JSON preset"
    )
    source.add_argument("--preset", type=str.capitalize, choices=list(PRESETS))
    parser.add_argument(
        "--export-config",
        type=Path,
        help="Write the selected settings to JSON and exit",
    )
    parser.add_argument("--spp", type=int, help="Override samples per pixel")
    parser.add_argument("--seed", type=int, help="Override Sobol seed")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch", type=int, default=131072)
    parser.add_argument(
        "--device", choices=["auto", "cpu", "mps", "cuda"], default="auto"
    )
    parser.add_argument(
        "--linear", action="store_true", help="Save float32 lighting layers as NPZ"
    )
    parser.add_argument(
        "--rays",
        choices=["auto", "embree", "metal"],
        default="auto",
        help="Ray query backend. Metal requires MPS shading",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Synchronize around ray batches for stage timings",
    )
    args = parser.parse_args(namespace=Options())
    try:
        if args.config:
            settings = Settings.load(args.config)
        elif args.preset:
            settings = PRESETS[args.preset]
        else:
            settings = DEFAULT if args.export_config else replace(DEFAULT, samples=8)
        if args.spp is not None:
            settings = replace(settings, samples=args.spp)
        if args.seed is not None:
            settings = replace(settings, seed=args.seed)
        if args.export_config:
            settings.save(args.export_config)
            print(args.export_config)
            return
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if not 1 <= args.threads <= 128 or args.batch < 1 or args.width < 16:
        parser.error("Use 1–128 threads, positive batch size and width of at least 16.")
    device = choose(args.device)
    torch.set_num_threads(args.threads)
    t = time.perf_counter()
    scene = Scene(args.scene or materials.prepare(log=lambda line: None), device, settings=settings)
    camera = Film.preset(scene, args.view, args.width).framed(settings)
    sync(device)
    setup = time.perf_counter()
    backend = select(scene, args.threads, args.rays)
    if backend.fallback:
        print("Metal unavailable, using Embree:", backend.fallback)
    sync(device)
    built = time.perf_counter()
    if args.profile:
        # Exclude the first dispatcher invocation and kernel setup from hot timings.
        warmup = Studio(scene, backend.query, wavefront=backend.name == "metal")
        render(warmup, Film.preset(scene, "bust", 64), 1, 4096, settings.seed)
        sync(device)
    profiler = TimedQuery(backend.query) if args.profile else None
    studio = Studio(scene, profiler or backend.query, wavefront=backend.name == "metal")
    sync(device)
    ready = time.perf_counter()
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    print(
        f"{camera.width}x{camera.height} {settings.samples} spp / torch {device} / {backend.name}",
        flush=True,
    )
    start = time.perf_counter()
    layers = render(studio, camera, settings.samples, args.batch, settings.seed)
    # Force completion before recording timing on asynchronous backends.
    sync(device)
    post = time.perf_counter()
    scale = camera.span / camera.width
    direct, indirect = lighting(layers, scale, settings)
    beauty = display(direct + settings.bounce * indirect, settings)
    sync(device)
    finish = time.perf_counter()
    prefix = args.view

    def png(name: str, value: Tensor) -> None:
        save(output / f"{prefix}-{name}.png", value)

    png("beauty", beauty)
    png("direct", display(direct, settings))
    png("bounce", display(indirect * 4, settings))
    png("albedo", layers.albedo.clamp_min(0).pow(1 / 2.2))
    png("normal", (layers.normal * 0.5 + 0.5) * layers.coverage)
    png("depth", ((4800 - layers.depth) / 1500 * layers.coverage).expand(-1, -1, 3))
    png("ao", (layers.coverage - layers.ao).expand(-1, -1, 3))
    if args.linear:
        write_linear(output, prefix, direct, indirect, layers.indirect, settings)
    settings.save(output / f"{prefix}-config.json")
    report = {
        "view": args.view,
        "width": camera.width,
        "height": camera.height,
        "spp": settings.samples,
        "seed": settings.seed,
        "device": str(device),
        "ray_query": backend.name,
        "requested_rays": args.rays,
        "fallback": backend.fallback,
        "scene_s": round(setup - t, 4),
        "backend_setup_s": round(built - setup, 4),
        "warmup_s": round(ready - built, 4),
        "wavefront": studio.wavefront,
        "profile": profiler.report(post - start) if profiler else None,
        "torch": torch.__version__,
        "triangles": len(scene.faces),
        "vertices": len(scene.vertices),
        "threads": args.threads,
        "load_s": round(start - t, 3),
        "render_s": round(post - start, 3),
        "post_s": round(finish - post, 3),
    }
    (output / f"{prefix}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
