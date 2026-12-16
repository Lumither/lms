"""Work outside Blender. Everything below starts the project's own Python and reads what it wrote.

    baking.py      python -m lms.engine.worker, for the Physics panel
    measuring.py   python -m lms.metrics.frame_inspection, for the overlays

Blender's Python has no PyTorch, so its process ends here.
"""
