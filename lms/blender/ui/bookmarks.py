"""The scene's list of frames to return to: those saved for its clip, and those an experiment brought along.

Every edit is written to the clip's notes file at once, never to a run or to the .blend.
Blender's own timeline markers are not used or changed.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import bpy

from lms.blender import camera
from lms.blender.playing import playback, scene_store
from lms.evaluation.shots import Bookmark, Camera, Notes, notes_path, read_notes, write_notes


class LMS_Bookmark(bpy.types.PropertyGroup):
    def renamed(self, _context: bpy.types.Context) -> None:
        if self.saved_label and self.name != self.saved_label:
            _write(self.id_data, lambda notes: replace(notes, bookmarks=tuple(
                replace(b, label=self.name) if (b.frame, b.label) == (self.frame, self.saved_label) else b for b in notes.bookmarks)))
            self.saved_label = self.name

    name: bpy.props.StringProperty(name="Label", update=renamed)
    frame: bpy.props.IntProperty()
    shot: bpy.props.StringProperty()  # JSON, empty without one
    saved_label: bpy.props.StringProperty()  # the label in the notes file; empty for an experiment's bookmark


def path(scene: bpy.types.Scene) -> Path:
    clip = scene_store.clip(scene)
    return notes_path(clip.character.id, clip.motion.id)


def load(scene: bpy.types.Scene, supplied: tuple[Bookmark, ...]) -> None:
    """Fill the list. Raises ValueError if the notes file is damaged."""
    notes = read_notes(path(scene))
    scene.lms_bookmarks.clear()
    for bookmark, saved in sorted([(b, True) for b in notes.bookmarks] + [(b, False) for b in supplied], key=lambda pair: pair[0].frame):
        item = scene.lms_bookmarks.add()
        item.name, item.frame = bookmark.label, bookmark.frame
        item.shot = json.dumps(asdict(bookmark.shot)) if bookmark.shot else ""
        item.saved_label = bookmark.label if saved else ""


def add(scene: bpy.types.Scene, label: str, with_shot: bool) -> None:
    """Save the current frame, replacing a bookmark of the same frame and label."""
    bookmark = Bookmark(scene.frame_current, label, camera.shot(scene) if with_shot else None)
    _change(scene, lambda notes: replace(notes, bookmarks=(*_without(notes, bookmark.frame, label), bookmark)))


def remove(scene: bpy.types.Scene, frame: int, label: str) -> None:
    _change(scene, lambda notes: replace(notes, bookmarks=_without(notes, frame, label)))


def jump(scene: bpy.types.Scene, item: LMS_Bookmark) -> None:
    """Go to the frame, and to the bookmark's shot if it has one.
    Raises ValueError outside the source's coverage, or if the character lacks the shot's bone."""
    playback.go_to(scene, item.frame)
    if item.shot:
        camera.set_shot(scene, Camera.from_dict(json.loads(item.shot)))


def save_shot(scene: bpy.types.Scene) -> None:
    shot = camera.shot(scene)
    _write(scene, lambda notes: replace(notes, shot=shot))


def restore_shot(scene: bpy.types.Scene) -> None:
    """Raises ValueError if no shot was saved for this clip."""
    shot = read_notes(path(scene)).shot
    if shot is None:
        raise ValueError("No shot is saved for this clip")
    camera.set_shot(scene, shot)


def _without(notes: Notes, frame: int, label: str) -> tuple[Bookmark, ...]:
    return tuple(b for b in notes.bookmarks if (b.frame, b.label) != (frame, label))


def _write(scene: bpy.types.Scene, edit: Callable[[Notes], Notes]) -> None:
    """Apply an edit to the notes as they are on disk now, since another window may have changed them."""
    write_notes(path(scene), edit(read_notes(path(scene))))


def _change(scene: bpy.types.Scene, edit: Callable[[Notes], Notes]) -> None:
    """Edit the notes and show the new list."""
    _write(scene, edit)
    supplied = tuple(Bookmark(i.frame, i.name, Camera.from_dict(json.loads(i.shot)) if i.shot else None)
                     for i in scene.lms_bookmarks if not i.saved_label)
    load(scene, supplied)
