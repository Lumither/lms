"""MMD experiments from the command line: prepare, look, simulate, compare.

    uv run lms eval                                              # the motion, in Luminous
    uv run lms eval --renderer solid --frames foot               # without the renderer, on a short window
    uv run lms eval --physics bullet --frames foot               # the rigid-body reference
    uv run lms eval --preset mesh-cloth --frames 4650-4850 --at 4817 --track 左足 --overlays crossings
    uv run lms compare mesh-cloth bone-lattice --frames 4650-4850 --at 4817
    uv run lms bake bone-lattice --frames foot --set skirt.drag=3
    uv run lms view SCENE.blend --physics bullet                 # a scene saved earlier

--frames takes full, a window named by the motion such as turn or foot, or FIRST-LAST with both ends included.
bake prints the cache path on standard output and everything else on standard error.
--assets, --cache and --blender before the command replace this machine's choices for one call.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from lms.workspace.machine import OVERRIDES

if TYPE_CHECKING:
    from lms.evaluation.shots import Camera
    from lms.physics.files import Resolved
    from lms.preparation.clip_files import ClipFiles

WARMUP = 60


def main() -> int:
    args = parse()
    for name, variable in OVERRIDES.items():  # before anything reads them, here and in every process started from here
        if value := getattr(args, f"use_{name}"):
            os.environ[variable] = value
    try:
        return args.run(args)
    except subprocess.CalledProcessError as error:
        print(f"error {Path(error.cmd[0]).name} ended with status {error.returncode}; the reason is above", file=sys.stderr)
        return 2
    except (ValueError, FileNotFoundError, RuntimeError) as error:  # ConfigError is a ValueError
        print(f"error {error}", file=sys.stderr)
        return 2


def parse(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="lms", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in OVERRIDES:
        parser.add_argument(f"--{name}", dest=f"use_{name}", metavar="PATH")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    clip = argparse.ArgumentParser(add_help=False)
    clip.add_argument("--clip", default="yyb-10th/patchwork-staccato", metavar="CHARACTER/MOTION")
    simulated = argparse.ArgumentParser(add_help=False, parents=[clip])
    simulated.add_argument("--warmup", type=int, metavar="FRAMES", help=f"extra frames simulated before the first reviewed one ({WARMUP})")
    simulated.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="override a physics setting")
    window = argparse.ArgumentParser(add_help=False)
    window.add_argument("--renderer", default="luminous", choices=("luminous", "solid"))
    window.add_argument("--ground", action="store_true", help="start with a floor and a shot that looks down on it")
    window.add_argument("--at", metavar="FRAME|BOOKMARK", help="open paused there, with the shot saved in the bookmark")
    shot = window.add_mutually_exclusive_group()
    shot.add_argument("--track", metavar="BONE", help="PMX name of a bone the camera follows, such as 左足")
    shot.add_argument("--saved-shot", action="store_true", help="start with the shot saved for this clip")
    window.add_argument("--view", default="front", choices=("front", "left", "right", "back"), help="direction of --track")
    window.add_argument("--height", type=float, default=0.7, help="visible height of --track, in metres")
    window.add_argument("--overlays", nargs="+", default=[], choices=("crossings", "strain"), help="measurements to draw; needs a mesh-cloth run")
    window.add_argument("--background", action="store_true", help="no window; for checks")
    window.add_argument("--script", type=Path, help="Python file to run in the opened session; for checks")

    look = commands.add_parser("eval", parents=[simulated, window], help="open a clip in Blender: plain motion, a preset or Bullet")
    source = look.add_mutually_exclusive_group()
    source.add_argument("--preset", help="physics preset by name, see lms/physics/presets.py")
    source.add_argument("--config", type=Path, metavar="FILE.toml", help="physics settings from a file")
    source.add_argument("--physics", choices=("none", "bullet"), default="none", help="no physics, or the rigid-body reference")
    look.add_argument("--frames", help="full for plain motion, foot with physics")
    look.add_argument("--pivots", choices=("aligned", "stock"), help="torso pivots, instead of the motion's own choice; not with a preset")
    look.set_defaults(run=evaluate)

    bake = commands.add_parser("bake", parents=[simulated], help="simulate, or find the same finished run")
    bake.add_argument("preset", help="preset name or TOML file")
    bake.add_argument("--frames", default="foot")
    bake.set_defaults(run=bake_run)

    compare = commands.add_parser("compare", parents=[simulated, window], help="open two runs in slots A and B")
    compare.add_argument("presets", nargs=2, metavar="PRESET", help="preset name or TOML file")
    compare.add_argument("--frames", default="foot")
    compare.set_defaults(run=compare_runs)

    view = commands.add_parser("view", parents=[clip, window], help="open a saved scene")
    view.add_argument("scene", type=Path)
    view.add_argument("--physics", default="none", choices=("none", "bullet", "keyed"), help="what moves the cloth in that scene")
    view.add_argument("--frames", help="stored with physics, else full")
    view.set_defaults(run=view_scene)

    commands.add_parser("doctor", help="what is ready and what repairs the rest; changes nothing").set_defaults(run=doctor)
    commands.add_parser("prepare", help="compile libraries and install MMD Tools").set_defaults(run=prepare_toolchain)
    clips = commands.add_parser("prepare-clip", help="build or find a clip's recordings, player and materials")
    clips.add_argument("character")
    clips.add_argument("motion")
    clips.set_defaults(run=prepare_files)
    prepare_character = commands.add_parser("prepare-character", help="build or find a character's materials for Luminous")
    prepare_character.add_argument("character")
    prepare_character.set_defaults(run=prepare_materials)
    studio = commands.add_parser("studio", help="light and render the character in her bind pose")
    studio.add_argument("--background", action="store_true", help="no window; for checks")
    studio.add_argument("--script", type=Path, help="Python file to run in the opened session; for checks")
    studio.set_defaults(run=open_studio)
    commands.add_parser("package-addon", help="pack the Luminous add-on for your own Blender").set_defaults(run=package_addon)
    return parser.parse_args(arguments)


# ---------------------------------------------------------------------------
# Simulate and look


def evaluate(args: argparse.Namespace) -> int:
    """Check the whole request before anything is prepared, simulated or opened."""
    preset = args.preset or args.config
    if preset:
        if args.pivots:
            raise ValueError("--pivots belongs to plain motion and Bullet; runs are simulated with the motion's own pivots")
        check_presets(args, preset)
        return open_runs(args, args.frames or "foot", preset)
    if args.set:
        raise ValueError("--set changes a preset; add --preset or --config")
    if args.overlays:
        raise ValueError("--overlays measure a simulated run; add --preset or --config")
    if args.warmup is not None and args.physics == "none":
        raise ValueError("--warmup belongs to physics; add --preset, --config or --physics bullet")

    from lms.preparation import clips
    from lms.workspace import legacy

    files = chosen_clip(args)
    if args.physics == "none":
        review = args.frames or "full"
        if review != "full":
            files.motion.frames(review)
        wanted = files.motion_scene(args.pivots)
        scene = legacy.motion_scene(wanted.path, wanted.record) or clips.motion_scene(files, args.pivots)
        return open_scene(args, files, scene, "motion", review)
    frames = None if args.frames == "full" else files.motion.frames(args.frames or "foot")
    warmup = WARMUP if args.warmup is None else args.warmup
    wanted = files.bullet_scene(frames, warmup, args.pivots)
    scene = legacy.bullet_scene(wanted.path, wanted.record) or clips.bullet_scene(files, frames, warmup, args.pivots)
    return open_scene(args, files, scene, "bullet", "stored")


def compare_runs(args: argparse.Namespace) -> int:
    check_presets(args, *args.presets)
    return open_runs(args, args.frames, *args.presets)


def bake_run(args: argparse.Namespace) -> int:
    check_presets(args, args.preset)
    _, runs = simulate(args, args.frames, args.preset)
    print(runs[0].path)
    return 0


def check_presets(args: argparse.Namespace, *presets: str | Path) -> None:
    """Raise ConfigError for a preset or override that cannot be used."""
    for preset in presets:
        for warning in resolved(args, preset).warnings():
            print(f"warning {warning}", file=sys.stderr)


def resolved(args: argparse.Namespace, preset: str | Path) -> Resolved:
    """The preset, then the character's own settings, then --set."""
    from lms.physics.files import resolve

    return resolve(preset, character=chosen_clip(args).character.physics, overrides=args.set)


def simulate(args: argparse.Namespace, frames: str, *presets: str | Path):  # noqa: ANN201 - Window and Run import torch
    """The window and one finished run per preset, baked if needed."""
    from lms.clip import Clip
    from lms.preparation.clips import prepare_clip

    files = chosen_clip(args)
    character, motion = files.character, files.motion
    if frames != "full":
        files.motion.frames(frames)
    prepare_clip(character, motion, log=_to_stderr)
    clip = Clip.open(character, motion)
    review = clip.frames if frames == "full" else files.motion.frames(frames)
    window = clip.window(review.first, review.last, warmup=WARMUP if args.warmup is None else args.warmup)
    chosen = [resolved(args, preset) for preset in presets]
    return window, [window.bake(choice.physics, log=_to_stderr, sources=choice.sources) for choice in chosen]


def open_runs(args: argparse.Namespace, frames: str, *presets: str | Path) -> int:
    from lms.evaluation import Evaluation, Overlay, Renderer
    from lms.evaluation.launch import open_request

    files = chosen_clip(args)
    frame, camera = opening(args, files)
    window, runs = simulate(args, frames, *presets)
    evaluation = Evaluation(window)
    evaluation.ground, evaluation.camera = args.ground, camera
    if len(runs) == 2:
        evaluation.compare(*runs)
    else:
        evaluation.show(runs[0])
    open_request(evaluation.request(frame, Renderer(args.renderer), tuple(map(Overlay, args.overlays))), background=args.background, script=args.script)
    return 0


def view_scene(args: argparse.Namespace) -> int:
    source: Literal["motion", "bullet", "keyed"] = "motion" if args.physics == "none" else args.physics
    return open_scene(args, chosen_clip(args), args.scene.resolve(), source, args.frames or ("full" if source == "motion" else "stored"))


def open_scene(args: argparse.Namespace, files: ClipFiles, scene: Path, source: Literal["motion", "bullet", "keyed"], review: str) -> int:
    from lms.evaluation.launch import open_request
    from lms.evaluation.request import Overlay, Renderer, Request

    frame, camera = opening(args, files)
    open_request(Request(scene, source, files.character, files.motion, review, renderer=Renderer(args.renderer), ground=args.ground, frame=frame, camera=camera,
                         overlays=tuple(map(Overlay, args.overlays))), background=args.background, script=args.script)
    return 0


def opening(args: argparse.Namespace, files: ClipFiles) -> tuple[int | None, Camera | None]:
    """The frame and shot asked for on the command line; a bookmark brings its own shot."""
    from lms.evaluation.shots import Camera, View, notes_path, read_notes

    notes = read_notes(notes_path(files.character.id, files.motion.id))
    frame, shot = None, None
    if args.at and args.at.isdecimal():
        frame = int(args.at)
    elif args.at:
        found = next((b for b in notes.bookmarks if b.label.casefold() == args.at.casefold()), None)
        if found is None:
            raise ValueError(f"No bookmark {args.at!r}; saved for {files.id}: {', '.join(b.label for b in notes.bookmarks) or 'none'}")
        frame, shot = found.frame, found.shot
    if args.track:
        return frame, Camera.track(args.track, View(args.view), args.height)
    if args.saved_shot:
        if notes.shot is None:
            raise ValueError(f"No shot is saved for {files.id}; use Save Shot in the Camera panel")
        return frame, notes.shot
    return frame, shot


def chosen_clip(args: argparse.Namespace) -> ClipFiles:
    from lms import assets
    from lms.preparation.clip_files import ClipFiles

    character, slash, motion = args.clip.partition("/")
    if not slash:
        raise ValueError(f"--clip expects CHARACTER/MOTION, got {args.clip!r}")
    return ClipFiles(assets.character(character), assets.motion(motion))


def _to_stderr(line: str) -> None:
    if not line.startswith("progress "):
        print(line, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Prepare and package


def doctor(_: argparse.Namespace) -> int:
    from lms.preparation import doctor

    return doctor.main()


def prepare_toolchain(_: argparse.Namespace) -> int:
    from lms.preparation import toolchain

    return toolchain.main()


def prepare_files(args: argparse.Namespace) -> int:
    from lms import assets
    from lms.preparation.clips import prepare_clip

    prepare_clip(assets.character(args.character), assets.motion(args.motion))
    return 0


def prepare_materials(args: argparse.Namespace) -> int:
    from lms import assets
    from lms.preparation import materials

    materials.prepare(assets.character(args.character))
    return 0


def open_studio(args: argparse.Namespace) -> int:
    from lms.preparation import materials
    from lms.workspace import blender_process, native_libraries

    native_libraries.require("trace")
    materials.prepare(log=_to_stderr)
    subprocess.run(blender_process.command("studio", background=args.background, script=args.script), env=blender_process.environment(), check=True)
    return 0


def package_addon(_: argparse.Namespace) -> int:
    from lms.preparation.addon_package import package

    print(package())
    return 0


if __name__ == "__main__":
    sys.exit(main())
