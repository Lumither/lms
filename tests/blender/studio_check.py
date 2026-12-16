"""The static character in Blender, in the checkout's add-on: import, settings, a render and its passes."""

import sys
import tempfile

import bpy
import numpy as np

scene = bpy.context.scene
assert scene.name.startswith("Luminous Character") and scene.render.engine == "LUMINOUS_STUDIO", scene.name
assert not hasattr(scene.luminous, "backend") and not hasattr(scene.luminous, "lighting")
parts = sorted(o["luminousPart"] for o in scene.objects if "luminousPart" in o)
assert parts == list(range(42)), parts
bpy.ops.luminous.preset(preset="Pearl")
scene.luminous.device, scene.luminous.rays, scene.luminous.samples = "cpu", "embree", 4
scene.render.resolution_percentage = 15
assert "FINISHED" in bpy.ops.render.render()
with tempfile.TemporaryDirectory() as folder:
    bpy.data.images["Render Result"].save_render(f"{folder}/frame.png")
    image = bpy.data.images.load(f"{folder}/frame.png")
    pixels = np.array(image.pixels[:]).reshape(-1, 4)[:, :3]
assert pixels.std() > 0.05, pixels.std()
print(f"studio check: all passed ({len(parts)} parts, image deviation {pixels.std():.2f})")
sys.exit(0)
