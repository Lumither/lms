"""Opens Eval, the interactive Blender window, on runs or scenes.

    review = Evaluation(window)
    review.compare(a, b)
    review.camera = Camera.track(YYBBone.LEFT_THIGH)
    review.bookmark(4817, "Inspect thigh and skirt")
    review.open(frame=4817, renderer=Renderer.SOLID, overlays=[Overlay.CROSSINGS, Overlay.STRAIN])

Nothing starts before open(), which returns when the window closes.
This module never imports Blender; it makes a Request, and launch.py starts one Blender on it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from lms.engine.run import Run
from lms.evaluation.launch import open_request
from lms.evaluation.request import Overlay, Renderer, Request
from lms.evaluation.shots import Bookmark, Camera
from lms.preparation import clips
from lms.preparation.clip_files import ClipFiles

if TYPE_CHECKING:
    from lms.clip import Window


class Evaluation:
    """One review of a clip's window: up to two runs, a shot and bookmarks."""

    def __init__(self, window: Window) -> None:
        self.window = window
        self.camera: Camera | None = None  # None is the full shot
        self.ground = False
        self.runs: tuple[Run, ...] = ()
        self.bookmarks: list[Bookmark] = []

    def show(self, run: Run) -> None:
        """Review a single run. Raises ValueError if it lacks any reviewed frame."""
        self._choose(run)

    def compare(self, a: Run, b: Run) -> None:
        """Put two runs of the same motion in slots A and B. A is shown first.
        Raises ValueError if their recordings differ or one lacks any reviewed frame."""
        inputs = [run.provenance.get("record", {}).get("inputs") for run in (a, b)]
        if inputs[0] != inputs[1]:
            raise ValueError("The runs were simulated from different recordings")
        self._choose(a, b)

    def _choose(self, *runs: Run) -> None:
        for run in runs:
            if not run.frames.covers(self.window.review):
                raise ValueError(f"{run.path.name} covers {run.frames}, not {self.window.review}")
        self.runs = runs

    def bookmark(self, frame: int, label: str, shot: Camera | None = None) -> None:
        """Offer a frame in the window's bookmark list, beside the ones saved for this clip.
        Raises ValueError outside the clip."""
        if not self.window.clip.frames.first <= frame <= self.window.clip.frames.last:
            raise ValueError(f"Frame {frame} is outside the clip's {self.window.clip.frames}")
        self.bookmarks.append(Bookmark(frame, label, shot))

    def request(self, frame: int | None = None, renderer: Renderer = Renderer.LUMINOUS, overlays: Sequence[Overlay] = ()) -> Request:
        """What open() would hand to Blender. Starts nothing.
        Raises ValueError without a run, or for a frame that one of them lacks."""
        if not self.runs:
            raise ValueError("Choose what to look at first, with show or compare")
        if frame is not None and not all(run.frames.first <= frame <= run.frames.last for run in self.runs):
            raise ValueError(f"Frame {frame} is not simulated in {' and '.join(str(run) for run in self.runs)}")
        clip = self.window.clip
        return Request(ClipFiles(clip.character, clip.motion).player.path, "run", clip.character, clip.motion, str(self.window.review),
                       tuple(run.path for run in self.runs), renderer, self.ground, frame, self.camera, tuple(self.bookmarks), tuple(overlays))

    def open(self, frame: int | None = None, renderer: Renderer = Renderer.LUMINOUS, overlays: Sequence[Overlay] = ()) -> None:
        """Open the window, paused at `frame` or playing the review range. Returns when it closes.
        Raises CalledProcessError if Blender fails."""
        clip = self.window.clip
        request = self.request(frame, renderer, overlays)
        clips.player(ClipFiles(clip.character, clip.motion))
        open_request(request)
