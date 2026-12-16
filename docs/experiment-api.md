# Python experiments

[Set up](#set-up) · [Add a motion](#add-a-motion) · [Review in Blender](#review-in-blender) · [Physics parameters](PARAMETERS.md)

A new question about a recorded clip is one new Python file.
It says what varies, bakes or reuses the runs, measures them and opens two of them in Blender.

## Set up

You need macOS, [uv](https://docs.astral.sh/uv/), the Xcode command line tools and Blender 5.2.

```sh
make doctor     # look: what is here, what is missing, which command repairs it
make prepare    # Python environment, native libraries, MMD Tools
uv run lms prepare-clip yyb-10th patchwork-staccato    # recordings, player and materials of one clip
uv run lms eval                                        # watch it
```

`make prepare` installs Python dependencies in `.venv/`, builds native libraries in `build/native/` and writes `build/runtime.json` for Blender.
Recordings and bakes live in `gen/cache/` by default.

Make is only the way in, because it works before the Python environment exists.
Afterwards `uv run lms doctor` and `uv run lms prepare` do the same, and nothing else ever calls Make.

Clips prepare themselves when a command needs them. Libraries do not:
after a change to a C++ source, loading the old library fails and names `uv run lms prepare`.
Importing `lms` or printing a plan prepares nothing. Without recordings it names the command to run.

**Offline.** `make prepare OFFLINE=1` uses only what is on this machine, and names a missing file.
Every command accepts it, since it sets `UV_OFFLINE` for uv, our scripts and Blender.

**Other places.** Copy [local.example.toml](../local.example.toml) to `local.toml`.

| Choice | Option | Environment | `local.toml` | Otherwise |
| --- | --- | --- | --- | --- |
| Models and motions | `--assets` | `LMS_ASSETS` | `assets` | `assets/` |
| Recordings, scenes, runs, fields | `--cache` | `LMS_CACHE` | `cache` | `gen/cache/` |
| Blender's executable | `--blender` | `BLENDER` | `blender` | `/Applications`, `~/Applications`, then `PATH` |

The leftmost one given wins. A wrong path is an error and is never replaced by another.
Options stand before the command: `uv run lms --cache /Volumes/Fast/lms bake bone-lattice`.
Relative paths start at the checkout. A cache can serve several checkouts.

**After moving the checkout**, run `uv run lms prepare` once. It repairs the Python scripts; nothing is recompiled or recorded again.

An older uv may not list Python 3.15.
`uvx uv@latest python install 3.15` fetches it without upgrading uv itself.

## Write a study

One Python file shows the character, the motion, the algorithms, what varies and what is measured.

```python
from lms import Clip
from lms.assets import PatchworkStaccato, YYB10th
from lms.physics.contact import Capsules, GridSDF, SkinnedMesh
from lms.metrics import thigh_crossings
from lms.physics.presets import mesh_cloth

window = Clip.open(character=YYB10th, motion=PatchworkStaccato).window(4650, 4850, warmup=60)

base = mesh_cloth()
contacts = {"exact": SkinnedMesh(), "capsules": Capsules(), "grid": GridSDF()}
variants = {label: base.replace(garment=base.garment.replace(body_contact=contact)) for label, contact in contacts.items()}
print(window.plan(variants))

for label in ("exact", "capsules"):
    run = window.bake(variants[label])
    print(label, thigh_crossings(run, frames=window.review))
```

```sh
uv run python -m experiments.body_contact                                          # print the checked plan
uv run python -m experiments.body_contact --bake capsules mesh                     # bake or reuse, then measure
uv run python -m experiments.body_contact --frames 4650 4660 --open capsules mesh  # compare in Blender
uv run python -m experiments.skirt_resolution                                      # resolution at fixed substeps
uv run python -m experiments.thigh_clearance                                       # a metric on recorded motion alone
```

- Physics is made of values that never change. `replace` gives a checked copy.
  Editors complete its arguments, and `uv run pyright` finds a misspelled field, a wrong type or a part in the wrong place.
  `dataclasses.replace` works too, but type checkers do not look inside it.
- Labels are for you. What runs is the value behind them.
  `plan` prints what differs from the first variant, and refuses two that would simulate the same thing.
- All ranges include both ends. This window simulates 4590-4850 and reviews 4650-4850.
- `bake` returns a `Run` with the cache path, physics, frames and provenance.
  Equal simulations are run once, however they were described.
- The triangle-mesh garment amplifies rounding errors to centimetres within seconds.
  Compare several starting frames for each variant before ranking them.
- Metrics read finished runs. Missing data gives a report marked *unavailable*, never zeros.

`uv run python -m pydoc lms.metrics` shows the exact definitions of a crossing, a touch and a hit.

## Build physics from parts

```python
from lms import Physics
from lms.physics.contact import FittedCapsules, GridSDF
from lms.physics.cloth import MeshGarment
from lms.physics.hair import TreeHair
from lms.physics import RampFromBindPose, Solver
from lms.physics.tie import RodTie

physics = Physics(
    garment=MeshGarment(body_contact=GridSDF(), substeps=192),
    tie=RodTie(rows=9),
    hair=TreeHair(drag=5, tail="straight"),
    contact=FittedCapsules(percentile=75, sleeves=True),
    solver=Solver(start=RampFromBindPose(frames=45)),
)
```

| Part | Choices |
| --- | --- |
| `garment` | `LatticeSkirt`, `MeshGarment`, or `None` |
| `garment.body_contact`, mesh garment only | `SkinnedMesh`, `Capsules`, `GridSDF`, `NeuralSDF`, or `None` for no contact |
| `tie` | `RodTie`, `ClothTie`, or `None` |
| `hair` | `TreeHair` (the rod bundle), `RodHair`, `ShapeHair`, or `None` |
| `contact`, for hair, tie and lattice | `PmxCapsules`, `FittedCapsules`, `SkinnedSurface`, `HybridContact` |
| `solver.start` | `RampFromBindPose`, `PlaceOnFirstPose`, `ContinueFrom` |

A part left out has its default, which is older and plainer than the presets: no hair, a cloth tie, PMX capsules.
Start from [lms/physics/presets.py](../lms/physics/presets.py) unless you want to see every choice.
[PARAMETERS.md](PARAMETERS.md) lists every field with unit, range and default.

**Export what you ran.** A file holds every value that is read, with units:

```python
from pathlib import Path
from lms.physics.files import load, to_toml

Path("mine.toml").write_text(to_toml(physics, "My variant"))
assert load("mine.toml") == physics
```

`uv run lms eval --config mine.toml` plays it, `uv run lms bake mesh-cloth --set garment.substeps=64` changes single values by name,
and the Physics panel imports and exports the same files.
All four ways lead to the same run if they mean the same simulation.

## Add a motion

A motion is a value. Nothing has to be registered:

```python
from lms import Clip, Frames
from lms.assets import Motion, Pivots, YYB10th
from lms.preparation.clips import prepare_clip

spin = Motion(id="spin", name="Spin test", file="My dance/spin.vmd", pivots=Pivots.STOCK, windows={"turn": Frames(120, 180)})
prepare_clip(YYB10th, spin)          # record it once, about 45 s
clip = Clip.open(character=YYB10th, motion=spin)
```

`file` is relative to the asset root. `id` names its folder and its notes; `name` is for people.
`Pivots.ALIGNED` moves the torso pivots, for motions whose notes ask for it.

To use a motion by name on the command line as well, describe it in `configs/motions/spin.toml`:

```toml
motion = "My dance/spin.vmd"
pivots = "stock"

[windows]
turn = "120-180"
```

Then `uv run lms eval --clip yyb-10th/spin --frames turn` finds it.

Each clip keeps its own recordings, named by their inputs: model, motion, pivots, Blender, MMD Tools and exporter code.
A changed motion file makes new recordings for its clip and leaves all others alone.
Characters need the rig of `YYB10th`; anything else is refused.

### Patchwork Staccato, Amayu

Keep the original `ReadMe.txt` and the extracted v1.07 VMD together in `assets/patchwork-amayu/`.
Name the VMD `amayu-v107.vmd` to match [the motion definition](../configs/motions/patchwork-amayu.toml).
The distribution contains a second ZIP. Its password is in the author's readme.

```sh
uv run lms eval --clip yyb-10th/patchwork-amayu --renderer solid --at 521
uv run lms prepare-clip yyb-10th patchwork-amayu
uv run lms eval --clip yyb-10th/patchwork-amayu --preset bone-lattice --frames grab-left
```

This take has no facial morph keys or audio. Frame 521 is the author's sync cue.
`grab-left`, `grab-both`, `grab-repeat` and `grab-end` mark gestures intended for a long skirt.
The windows add no hand constraints. Keep the motion local and follow the distribution's
noncommercial use and credit instructions for とあ, K'suke and 猫八あまゆ.

## Review in Blender

Eval is one Blender window on one clip, with everything under **N, Eval**.
Playback, shots and measurements are independent: none of them simulates anything or changes a run.

```sh
uv run lms eval --renderer solid --frames foot                   # the motion alone; needs neither recordings nor Luminous
uv run python -m experiments.skirt_inspection                    # a review written in Python: the plan
uv run python -m experiments.skirt_inspection --open             # mesh cloth and lattice at frame 4817
uv run lms eval --preset mesh-cloth --frames 4650-4850 --renderer solid --at 4817 --track 左足 --overlays crossings strain
uv run lms compare bone-lattice mesh-cloth --frames 4650-4850 --at 4817
```

**Return to a shot.** In Camera, set the shot and press *Save Shot*; or add a bookmark in Playback with its camera button on.
Both are kept per clip in `notes/` under the cache root, and open again with

```sh
uv run lms eval --preset mesh-cloth --frames 4650-4850 --at "Thigh in skirt"     # a bookmark, with its shot
uv run lms eval --preset mesh-cloth --frames 4650-4850 --at 4817 --saved-shot
```

**The same from Python:**

```python
from lms import Clip
from lms.assets import PatchworkStaccato, YYB10th, YYBBone
from lms.evaluation import Camera, Evaluation, Overlay, Renderer, View
from lms.physics.presets import bone_lattice, mesh_cloth

window = Clip.open(character=YYB10th, motion=PatchworkStaccato).window(4650, 4850, warmup=60)
review = Evaluation(window)
review.compare(window.bake(mesh_cloth()), window.bake(bone_lattice()))
review.camera = Camera.track(YYBBone.LEFT_THIGH, view=View.LEFT, height=0.9)
review.bookmark(4817, "Inspect thigh and skirt")
review.open(frame=4817, renderer=Renderer.SOLID, overlays=[Overlay.CROSSINGS, Overlay.STRAIN])
```

`open` returns when the window closes. `review.request(...)` shows what it would open, without starting anything.

- **Simulated** is what a run covers, warm-up included. **Review** is the loop. Both include their ends.
  Outside the simulated frames the character shows no physics, and the window says so.
- **This viewport** can be turned or follow a bone. **Shot for F12** is separate: a camera that stands still or tracks a bone.
  `YYBBone` names the usual bones; any PMX name works as text. Views are stage directions and do not turn with the character.
  The projection is orthographic, so *Distance* is the visible height.
- **Crossings** are edges of the rendered garment and thigh skin that pass through each other, as defined in
  [crossings.py](../lms/metrics/crossings.py). They are not depths, and not contacts the solver found.
- **Strain** is the change in length of edges of the simulated sheets, relative to the solver's rest lengths.
  Runs store positions to about 0.2 mm, so a 2 mm edge is only known to about 20%. The legend gives rest lengths for that reason.
- Overlays measure a frame once the playhead rests on it. They exist for mesh-cloth runs only.
- Switching off a part under Inspection only hides its motion.
  To learn what the rest does without it, change the setting and bake.
- Solid needs Blender and MMD Tools. Luminous is loaded when chosen; if it is not prepared, Solid carries on and says what to run.

Runs are checked before they are shown. One from another rig, body, scale or motion is refused, and the last one stays.

## Follow the code

```text
experiments/          one file per question
lms/
  __init__.py         Clip, Window, Frames, Physics, Run, Evaluation
  __main__.py         the same functions from the command line
  assets.py           characters and motions as values
  clip.py             a recorded clip, its windows, bake and plan
  physics/            what is simulated
    contact/ cloth/ hair/ tie/      settings.py, and the algorithms that read it
    guides.py rods.py               shared by hair, tie and lattice skirt
    bones/                          the solver that couples those three
    native.py                       the kernels in csrc/
    presets.py files.py             starting points; TOML and NAME=VALUE
  engine/             runs a simulation, names it, stores it
  metrics/            reads finished runs
  evaluation/         what Eval should open, and starting it
  blender/            everything that imports bpy
    building/ playing/ ui/          scenes and recordings; the current frame; panels
    workers/                        where Blender's process ends
  motion/             recorded rig and surface, transforms, skinning
  preparation/        makes a checkout and its clips ready
  workspace/          this machine: paths, tools, libraries
  interop/            NumPy files
csrc/                 bones.cpp, garment.cpp, contact.cpp
```

Imports go one way: `workspace`, `interop`, `assets`, `motion`, `physics`, `engine`, then `metrics`, `evaluation` and `clip`, then Blender and the command line.
[test_architecture.py](../tests/test_architecture.py) holds the exact rules and fails on a cycle, also one inside a function.

**From an experiment to its kernel.**
[body_contact.py](../experiments/body_contact.py) puts `GridSDF()` into a `MeshGarment` and calls `window.bake(physics)`.

1. [clip.py](../lms/clip.py): `Window.bake` adds the clip's recordings and frames.
2. [engine/bake.py](../lms/engine/bake.py): names the run with [identity.py](../lms/engine/identity.py), and returns a finished one if there is.
   Otherwise it runs the two solvers in order and publishes the result.
3. [physics/bones/simulation.py](../lms/physics/bones/simulation.py): hair and tie.
   [construction.py](../lms/physics/bones/construction.py) collects their guides, and [solver.py](../lms/physics/bones/solver.py) steps [csrc/bones.cpp](../csrc/bones.cpp).
4. [physics/cloth/mesh_garment.py](../lms/physics/cloth/mesh_garment.py): the garment.
   [mesh_solver.py](../lms/physics/cloth/mesh_solver.py) steps `garment_frame` in [csrc/garment.cpp](../csrc/garment.cpp).
5. [physics/contact/body_queries.py](../lms/physics/contact/body_queries.py): `make_body_query` turns the setting into its algorithm.

| Setting | Algorithm | Runs in |
| --- | --- | --- |
| `SkinnedMesh` | [lower_body.py](../lms/physics/contact/lower_body.py) | C++, [csrc/garment.cpp](../csrc/garment.cpp) and [contact.cpp](../csrc/contact.cpp) |
| `Capsules` | `CapsuleQuery` in [body_queries.py](../lms/physics/contact/body_queries.py), fitted by [capsules.py](../lms/physics/contact/capsules.py) | Torch |
| `GridSDF`, `NeuralSDF` | [body_fields.py](../lms/physics/contact/body_fields.py) | Torch |
| `LatticeSkirt` | [cloth/lattice.py](../lms/physics/cloth/lattice.py), then `physics/bones/` | C++, [csrc/bones.cpp](../csrc/bones.cpp) |
| `TreeHair`, `RodHair`, `ShapeHair` | [hair/strands.py](../lms/physics/hair/strands.py), [rods.py](../lms/physics/rods.py), then `physics/bones/` | C++, [csrc/bones.cpp](../csrc/bones.cpp) |
| `RodTie`, `ClothTie` | [tie/guides.py](../lms/physics/tie/guides.py), then `physics/bones/` | C++, [csrc/bones.cpp](../csrc/bones.cpp) |
| `PmxCapsules`, `FittedCapsules`, `SkinnedSurface`, `HybridContact` | [bone_rules.py](../lms/physics/contact/bone_rules.py), [character_surface.py](../lms/physics/contact/character_surface.py) | C++, [csrc/contact.cpp](../csrc/contact.cpp) |

**From a stored run to a measurement.**
`Run.open` in [engine/run.py](../lms/engine/run.py) reads settings, frames and provenance, without PyTorch or a solver.
`thigh_crossings` in [metrics/crossings.py](../lms/metrics/crossings.py) then loads its arrays and the recorded surface.

**From Eval to a worker.**
[evaluation/review.py](../lms/evaluation/review.py) makes a [Request](../lms/evaluation/request.py), and [launch.py](../lms/evaluation/launch.py) starts Blender on it.
Inside, [blender/eval.py](../lms/blender/eval.py) opens the scene, and `on_frame` in [playback.py](../lms/blender/playing/playback.py) applies each frame.
[camera.py](../lms/blender/camera.py) owns the tracked shot.
Blender has no PyTorch, so simulation and measurement leave its process in two places.
The Luminous viewport has a worker of its own, started by [bridge.py](../studio/luminous_studio/bridge.py).

| In Blender | Starts |
| --- | --- |
| [workers/measuring.py](../lms/blender/workers/measuring.py) | `python -m lms.metrics.frame_inspection`; [drawing.py](../lms/blender/drawing.py) shows the result |
| [workers/baking.py](../lms/blender/workers/baking.py) | `python -m lms.engine.worker`; [playback.py](../lms/blender/playing/playback.py) shows the run |

Importing a public name starts nothing and loads no solver: `from lms import Clip, Physics, Run, Evaluation` needs NumPy only.
PyTorch comes with the first bake, plan, measurement or tensor.

## Compute with tensors

Numbers inside LMS are torch tensors; C++ kernels do the heavy solving; files and Blender exchange NumPy arrays.

**A tensor operation** is a plain function.
Take leading batch dimensions, keep dtype and device, and let gradients flow:

```python
from lms import Clip
from lms.assets import PatchworkStaccato, YYB10th
from lms.motion.skinning import skin_points, to_world
from lms.motion.surface_recording import SurfaceRecording

body = SurfaceRecording.load(Clip.open(character=YYB10th, motion=PatchworkStaccato).surface)
bones = body.skin[4650:4851].double().requires_grad_()                     # [frame, bone, 3, 4]
points = to_world(skin_points(body.rest, body.weights_index, body.weights, bones), body.world)
points[..., 2].amin().backward()                                           # which bones hold the lowest point?
```

`run.tensors("guides")` gives a run's stored arrays the same way.

**A native kernel** borrows tensor memory through [native.py](../lms/physics/native.py).
Add its C struct or signature there, and pass arrays with `borrow` or `NativeStruct.point`.
They refuse the wrong dtype, another device, gaps in memory, and tensors that carry gradients.
Change a borrowed tensor only in place.
Solver state is float64 on the CPU. The solvers are not differentiable.

**A file or another program** gets a module in [lms/interop/](../lms/interop/).
Convert there once, and use tensors from then on.

## What names a run

| Changed | Simulated again? |
| --- | --- |
| Settings, simulated frames, recordings, rig binding | Yes |
| Solver source or library that the configuration uses, or the torch version | Yes |
| Grid or network file of the selected body query | Yes, that variant only |
| Review range, stride, metric code | No. The measurement gets a new key. |
| Camera, lights, render settings | No |

Older caches stay playable but are never picked up by `bake`.
Open one with `Run.open(path)`; `run.inputs_recorded` tells whether it names all its inputs.

## Where a change belongs

| Change | Place |
| --- | --- |
| A question, a loop over parameters | One file in `experiments/` |
| Your own preset for the command line and Blender | A TOML file in `configs/physics/` |
| What cloth, hair or tie is made of, or how it is solved | The domain's folder in `lms/physics/`, settings and algorithm side by side |
| A body query | `lms/physics/contact/`, with a test |
| A measurement | `lms/metrics/`, with shapes whose answer is known |
| A build or a check of this machine | `lms/preparation/` to do it, `lms/workspace/` to look |
| A button or a drawing | `lms/blender/ui/` or `drawing.py`; anything slow goes to `lms/blender/workers/` |

## Add an algorithm

Say the garment should collide with something new.

1. Describe it: a frozen class in [contact/settings.py](../lms/physics/contact/settings.py), with `setting(...)` for each number it really uses, and its place in `BodyContact`.
2. Name it for files: one entry in `BODY_CONTACT` in [cloth/settings.py](../lms/physics/cloth/settings.py). Validation, TOML, `--set`, the Blender panel and PARAMETERS.md follow from it.
3. Implement it as a `BodyQuery` and add a `case` to `make_body_query` in [contact/body_queries.py](../lms/physics/contact/body_queries.py).
   Pyright reports the missing case until you do.
4. If it has numbers, add their flat names to `Params` in [parameters.py](../lms/physics/parameters.py); importing fails with the difference if one is missing.
5. List new source files in [identity.py](../lms/engine/identity.py); a test fails if a bake loads one that is not listed.
6. Cite the paper beside the code, and test it on a shape whose answer is known.

The classes hold numbers and choices only. Tensors, networks and native handles are made when a bake starts.
