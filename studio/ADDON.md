# Luminous Studio · Blender add-on

The local add-on connects Blender's final render and viewport to Luminous Torch.
This build targets macOS. Blender is found as described in the [API guide](../docs/experiment-api.md#set-up).

## Run once

```sh
uv run lms studio
```

This opens the character in her bind pose, in a new Blender process with factory settings. Your saved preferences are unchanged.
Press **F12** or use **Render > Render Image** for a 480 x 720 image at 20 samples. Set **Scale** to 100% for the full 1200 x 1800 image.

For a dancing character use `uv run lms eval`, which loads the same add-on.

## Settings

The same controls appear in **Render Properties > Luminous Studio** and in the **Luminous** sidebar. Press **F12** after changing settings.

### Controls

Open each section by clicking its disclosure arrow. The settings are stored on the Blender scene. The presets replace every render parameter, including Samples and Seed. Use **Studio** to restore defaults, **Pearl** for softer light or **Neon** for stronger color spill. Use **Edit → Undo** to undo a preset or JSON import.

| Section | Controls |
| --- | --- |
| Render | Shading selects the tensor device. Auto tries CUDA, Apple MPS, then CPU. Ray Queries selects the intersection backend. Scale controls final resolution. Start with 20 samples at 40% and keep Seed fixed when comparing settings. |
| Camera | Select a camera and edit its Ortho Scale. Framing Zoom and Frame X/Y offset the final crop relative to the original frame. Positive X moves the crop right, positive Y moves it up. Only the additional framing controls travel with a preset. |
| Lighting | Key Light sets direction, color, intensity and penumbra width. Fill Light controls ambient light and the backdrop. Rim Light sets direction, edge falloff and the two reflection colors. Direction vectors point toward the light in renderer space. X points right, Y down and Z toward the default camera. |
| Materials | Skin controls softness, specular response and fringe shadows. Hair exposes both highlight lobes, including their widths and shifts. Eyes adjusts the iris and glints. Fabric includes sheer panels. Vinyl controls roughness and reflections. Emission drives surface light, color spill and bloom. |
| Global Illumination | Set Bounce Strength from 0 to 3. Zero removes bounce from Combined and preserves the separate Bounce pass. Light Spill controls the emission contribution at secondary hits. |
| Ambient Occlusion | Strength and radius of contact shading. Distance values use 1,200 renderer units per Blender unit. |
| Denoising | Adjust Direct Mix and Bounce Mix independently. Set both to zero to bypass filtering. Raise the guide weights to preserve more edges. |
| Bloom | Set intensity, radius and four halo weights. Zero intensity disables bloom. |
| Color Management | Exposure in stops, saturation and highlight knee affect Combined. Keep Blender on Standard with exposure 0 and gamma 1 to match the CLI. |

### Moving settings between machines

**Presets → Export JSON** saves the complete settings document. **Import JSON** validates it before applying any changes. A partial settings object uses Studio defaults for omitted fields. The device, output resolution, active camera, geometry, Blender view settings and file paths stay local. The rendered viewport updates automatically. Press F12 again to refresh Render Result.

```sh
uv run python -m luminous --preset Neon --export-config gen/Luminous-Torch/neon.json
uv run python -m luminous --config gen/Luminous-Torch/neon.json --view full --width 480 --out gen/Luminous-Torch/Neon
```

### GPU rendering and progressive preview

Under **Render**, choose **Shading → Apple MPS** and **Ray Queries → Metal** to require GPU ray tracing. **Auto** tries Metal when shading on MPS and reports a fallback to Embree if initialization fails. **Embree CPU** keeps the CPU acceleration structure for comparisons. CUDA uses Embree. Neither device setting is stored in presets.

Use **Numpad 0** for the scene camera or **Numpad 5** for a free orthographic view. Press **Z → Rendered**. In camera view, enable **N → Luminous → Camera to View** to move the actual camera while navigating. Turn it off to inspect the frame without changing the camera.

Each rendered viewport keeps a dedicated PyTorch worker. Camera and Luminous parameter edits reuse its textures and acceleration structure. Changes to mesh positions with the same topology use a BVH refit. Topology changes rebuild it. A new request interrupts stationary sampling between ray batches. The worker finishes at most one in-flight motion preview before picking up the latest view.

The status shows the active backend, motion resolution or current sample level, and the average samples per pixel after adaptive sampling. After about 160 ms without changes, the worker starts a fresh accumulation at the full viewport resolution. F12 runs independently with its original sampling and pass settings.

| Render control | Effect in the viewport |
| --- | --- |
| Viewport Long Edge / Viewport Samples | Set the stationary resolution limit and maximum samples per pixel. |
| Motion Scale | Start at 50% resolution while navigating, capped at 384 pixels on the long edge. Lower it for quicker updates. |
| Noise Threshold | Higher values let more pixels stop early. The default is 0.025. Zero forces uniform sampling. |
| Temporal Reprojection | Reuse compatible surface samples during motion and the initial refinement. Lighting, material and geometry changes clear history. |
| Variance-Guided Filter | Use estimated noise to guide the spatial denoiser. Turn it off to use the regular joint filter. |

For a fixed-sample comparison, set **Noise Threshold** to zero and disable **Variance-Guided Filter**. Wait for the final sample count. Temporal history never contributes to this settled image.

The preview covers the visible region and uses Standard sRGB. Framing adjustments apply to this region. Use F12 for the precise camera crop, Blender color management and full-resolution passes. Material Preview continues to show the glTF materials. Perspective views have no progressive preview.

In **Render Result**, choose **Combined**, **Direct** or **Bounce**. Direct includes bloom and ambient occlusion. Bounce is the filtered indirect contribution at unit strength. These two passes are linear HDR and remain independent of the slider. Combined applies the same highlight roll-off as the standalone PyTorch renderer before Blender's Standard display transform. The light rig is adjustable under Lighting.

The workspace Python needs PyTorch, NumPy and Pillow. Blender's bundled Python only handles scene export and pass import. F12 reads the evaluated geometry, visibility, UVs, normals and camera on each render. Materials and textures come from the prepared character, `uv run lms prepare-character yyb-10th`. Camera rotation leaves the studio lights fixed in world space. Only Embree with GPU shading transfers ray batches through CPU memory. Metal shares the MPS buffers.

## Install in an existing Blender session

1. Run `uv run lms package-addon` in the checkout. It prints the path of the ZIP.
2. In Blender, open **Edit > Preferences > Add-ons > Install from Disk** and select it. Enable **Luminous Studio**.
3. In the 3D Viewport press **N** and select the **Luminous** tab.
4. Select **Import Character** for a separate scene, or **Use Current Scene** if it already holds meshes Luminous knows. This sets the render engine, orthographic camera, Standard view transform and output settings.
5. Press **F12**. Use **Image → Save As** in Render Result to keep the image.

The package points to this checkout and its Python executable. After moving the checkout or changing Python, package and install it again. The ZIP contains no model and no compiled code.
Add-ons packaged before version 0.6 start a worker that no longer exists; replace them.
Scenes that chose the retired M20 renderer open normally and now render with Torch.

## Editing and limits

- Move, rotate or scale the orthographic camera, change its lens shift or clipping distances, and use square pixels. Perspective, render borders and non-square pixels are unsupported.
- The engine reads evaluated transforms, geometry, corner normals, the active UV map and render visibility. It renders objects with the exported part identifiers. Keep one material per object. Newly created untagged meshes are ignored.
- Materials, lighting, denoising and bloom come from Luminous. Blender shader node edits and scene lights do not drive the renderer. Material Preview uses the glTF materials. **Import Character** sets blended hair materials to **Dithered** so overlapping strands display correctly. **Use Current Scene** preserves your existing material settings.
- **Combined** is the final Luminous image converted for the Standard sRGB display.
- Render tasks use private scratch directories in `build/frames/`. The external worker uses the workspace Python. **Esc** cancels the worker and its renderer.

## Diagnostics

`uv run python -m unittest tests.test_studio` runs real workers without Blender: the camera mapping, the two linear layers against Combined, cancelling, and a whole viewport session.
`uv run python -m tests.blender studio` imports the character and renders through the actual engine in a headless Blender.
For errors inside Blender, start it from a terminal with `uv run lms studio` to see the traceback.
`uv run python -m luminous.benchmark` writes stage timings to `gen/Luminous-Torch/bench/report.json`. See [the GPU notes](../luminous/GPU.md).
