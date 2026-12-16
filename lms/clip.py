"""Recorded MMD clips and the windows experiments simulate and review."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from lms.assets import Character, Motion
from lms.engine.identity import simulation_identity
from lms.engine.run import Run
from lms.evaluation import Evaluation
from lms.frames import Frames
from lms.interop.rig_comparison import common_frames
from lms.motion.recording import Recording
from lms.physics import Physics
from lms.physics.composition import SCHEMA
from lms.preparation.clip_files import ClipFiles
from lms.workspace.paths import SIMULATIONS


@dataclass(frozen=True)
class Clip:
    """One character performing one motion, as recorded from Blender at 30 frames per second."""

    character: Character
    motion: Motion
    recording: Recording
    frames: Frames

    @classmethod
    def open(cls, character: Character, motion: Motion) -> Clip:
        """Locate a clip's recordings and check that they describe the same staged motion.

        Never builds anything.
        Raises FileNotFoundError if its assets or current recordings are missing (the message says what to run),
        and ValueError if the rig and surface recordings disagree on frames or placement."""
        recording = ClipFiles(character, motion).recording()
        assert recording.surface is not None
        return cls(character, motion, recording, common_frames(recording.rig_motion, recording.surface))

    def adapt(self, physics: Physics) -> Physics:
        """The same physics with the character's own settings, if it has any.
        Call it once, before your own changes: nothing applies them silently."""
        return SCHEMA.from_record(SCHEMA.to_record(physics) | {SCHEMA.lookup(key)[0].name: value for key, value in self.character.physics.items()}) \
            if self.character.physics else physics

    @property
    def surface(self) -> Path:
        """The recorded character surface, for SurfaceRecording.load."""
        assert self.recording.surface is not None  # open() requires it
        return self.recording.surface

    def window(self, first: int, last: int, *, warmup: int = 0) -> Window:
        """Review first..last (inclusive) after `warmup` extra simulated frames, fewer if the clip starts sooner.
        Settings add their own synthetic start on top (`solver.init`)."""
        review = Frames(first, last)
        if not self.frames.covers(review):
            raise ValueError(f"Frames {review} are outside the clip's {self.frames}")
        if warmup < 0:
            raise ValueError("warmup must not be negative")
        return Window(self, review, Frames(max(self.frames.first, first - warmup), last))


@dataclass(frozen=True)
class Window:
    """Frames to judge, and the frames simulated (and cached) to get there."""

    clip: Clip
    review: Frames
    simulated: Frames

    def find(self, physics: Physics) -> Run | None:
        """The finished run for these settings, inputs and code, or None.
        Never simulates."""
        identity = simulation_identity(physics, self.simulated, self.clip.recording)
        path = SIMULATIONS / f"{identity.key}.npz"
        return Run.open(path, reused=True) if path.exists() else None

    def bake(self, physics: Physics, *, log: Callable[[str], None] | None = None, sources: Mapping[str, str] | None = None) -> Run:
        """Simulate, or return the identical finished run.
        May take minutes; see engine.bake for failure behaviour.
        By default prints everything but per-frame progress.
        sources, from physics.files.resolve, is stored with a new run to say who set each value."""
        from lms.engine.bake import bake  # loads PyTorch and the solvers

        quiet = lambda line: None if line.startswith("progress ") else print(line, flush=True)  # noqa: E731
        return bake(physics, self.clip.recording, self.simulated, cache_dir=SIMULATIONS, log=log or quiet,
                    summarize_from=self.review.first, sources=sources)

    def plan(self, variants: Mapping[str, Physics]) -> str:
        """What baking these variants would do: ranges, each one's differences from the first, and
        whether a result exists.
        The names are only labels. Raises ValueError if two variants would simulate the same thing."""
        baseline = next(iter(variants.values()))
        lines = [f"{self.clip.character.name} / {self.clip.motion.name}: simulate {self.simulated}, review {self.review}"]
        seen: dict[str, str] = {}
        for name, physics in variants.items():
            settings = repr(SCHEMA.to_record(physics))  # equal exactly when the simulations are
            if settings in seen:
                raise ValueError(f"Variants {seen[settings]!r} and {name!r} would simulate the same thing")
            seen[settings] = name
            try:
                run = self.find(physics)
                state = f"cached {run.path.stem}" if run else "not baked"
            except FileNotFoundError as missing:
                state = f"cannot bake: {missing}"
            lines.append(f"  {name:12} {'; '.join(physics.differences(baseline)) or 'baseline':60} {state}")
        return "\n".join(lines)

    def compare(self, a: Run, b: Run) -> None:
        """Open both runs in Blender on the review frames, in slots A and B.
        Returns when Blender closes."""
        review = Evaluation(self)
        review.compare(a, b)
        review.open()
