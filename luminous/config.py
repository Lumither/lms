"""Portable Torch settings and Blender control metadata. Standard library only."""

# control() wraps dataclasses.field with immutable scalar or tuple defaults.
# ruff: noqa: RUF009
import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import TypeAlias, TypeVar

Vector: TypeAlias = tuple[float, float, float]
Value: TypeAlias = float | int | Vector
T = TypeVar("T", float, int, Vector)


@dataclass(frozen=True)
class Control:
    section: str
    label: str
    low: float
    high: float
    help: str

    def number(self, name: str, x: object) -> float:
        if (
            not isinstance(x, (float, int))
            or isinstance(x, bool)
            or not self.low <= x <= self.high
        ):
            raise ValueError(f"{name} must be between {self.low} and {self.high}")
        return float(x)


def control(
    default: T, section: str, label: str, low: float = 0, high: float = 4, tip: str = ""
) -> T:
    return field(
        default=default, metadata={"control": Control(section, label, low, high, tip)}
    )


@dataclass(frozen=True)
class Settings:
    samples: int = control(20, "Render", "Samples", 1, 512, "Samples per pixel")
    seed: int = control(42, "Render", "Seed", 0, 2147483647, "Sobol sampling seed")
    zoom: float = control(
        1.0,
        "Camera",
        "Framing Zoom",
        0.1,
        10,
        "Crop around the frame center without moving the camera",
    )
    shift_x: float = control(
        0.0,
        "Camera",
        "Frame X",
        -2,
        2,
        "Move the frame right in units of the original width",
    )
    shift_y: float = control(
        0.0,
        "Camera",
        "Frame Y",
        -2,
        2,
        "Move the frame up in units of the original height",
    )

    key_direction: Vector = control(
        (-0.57, -0.86, 1.02),
        "Key Light",
        "Direction",
        -2,
        2,
        "World direction toward the light. X right, Y down, Z toward the front camera",
    )
    key_color: Vector = control((0.86, 0.78, 0.74), "Key Light", "Color")
    key_power: float = control(1.0, "Key Light", "Intensity")
    key_size: float = control(
        0.23, "Key Light", "Softness", 0, 1.5, "Radius of the sampled light disk"
    )
    shadow_floor: float = control(
        0.055, "Key Light", "Shadow Floor", 0, 1, "Diffuse key light retained in shadow"
    )
    fill_color: Vector = control((0.192, 0.252, 0.419), "Fill Light", "Color")
    fill_power: float = control(1.0, "Fill Light", "Intensity")
    fill_gradient: float = control(0.35, "Fill Light", "Vertical Falloff", -0.9, 0.9)
    background: float = control(1.0, "Fill Light", "Backdrop Intensity")
    rim_direction: Vector = control(
        (0.82, -0.35, -0.73),
        "Rim Light",
        "Direction",
        -2,
        2,
        "World direction toward the rim light",
    )
    rim_color: Vector = control((1.12, 0.29, 0.62), "Rim Light", "Rose Color")
    rim_cool: Vector = control((0.14, 1.04, 1.25), "Rim Light", "Cool Color")
    rim_power: float = control(1.0, "Rim Light", "Intensity")
    rim_falloff: float = control(3.0, "Rim Light", "Edge Exponent", 0.1, 10)

    skin_tint: Vector = control((1.11, 0.91, 0.86), "Skin", "Tint")
    skin_soft: float = control(0.17, "Skin", "Body Softness", 0, 1)
    face_soft: float = control(0.45, "Skin", "Face Softness", 0, 1)
    skin_spec: float = control(0.52, "Skin", "Specular")
    skin_warmth: float = control(1.0, "Skin", "Shadow Warmth")
    fringe_shadow: float = control(1.0, "Skin", "Fringe Shadow", 0, 2)
    hair_tint: Vector = control((0.53, 1.0, 1.08), "Hair", "Tint")
    hair_primary: float = control(0.36, "Hair", "Primary Highlight", 0, 2)
    hair_width: float = control(0.102, "Hair", "Primary Width", 0.005, 0.8)
    hair_shift: float = control(0.055, "Hair", "Primary Shift", -0.8, 0.8)
    hair_secondary: float = control(0.15, "Hair", "Secondary Highlight", 0, 2)
    hair_secondary_width: float = control(0.19, "Hair", "Secondary Width", 0.005, 0.8)
    hair_secondary_shift: float = control(-0.16, "Hair", "Secondary Shift", -0.8, 0.8)
    hair_back: float = control(1.0, "Hair", "Backlight")
    eye_contrast: float = control(0.58, "Eyes", "Iris Contrast", 0, 1)
    eye_arc: float = control(0.22, "Eyes", "Iris Arc")
    eye_card: float = control(0.49, "Eyes", "Cornea Highlight")
    eye_glint: float = control(0.96, "Eyes", "Painted Highlight")
    eye_bounce: float = control(0.22, "Eyes", "Bounce Response", 0, 1)
    fabric_gain: float = control(0.81, "Fabric", "Albedo Gain", 0, 2)
    fabric_roughness: float = control(1.0, "Fabric", "Roughness Scale", 0.1, 3)
    film_gain: float = control(0.72, "Fabric", "Sheer Panel Gain", 0, 2)
    film_spec: float = control(1.0, "Fabric", "Sheer Reflection")
    vinyl_roughness: float = control(0.32, "Vinyl", "Roughness", 0.05, 1)
    vinyl_spec: float = control(1.0, "Vinyl", "Specular")
    vinyl_strip: float = control(1.0, "Vinyl", "Strip Reflection")
    cyan_emission: Vector = control((0.025, 1.15, 1.56), "Emission", "Cyan Lights")
    pink_emission: Vector = control((1.65, 0.025, 0.34), "Emission", "Pink Lights")
    stand_emission: Vector = control((0.015, 0.64, 0.99), "Emission", "Stand Lights")
    emission_power: float = control(
        1.0,
        "Emission",
        "Intensity",
        0,
        8,
        "Scales surface lights, color spill and bloom",
    )

    bounce: float = control(
        1.0,
        "Global Illumination",
        "Bounce Strength",
        0,
        3,
        "Combined only. The Bounce pass stays at unit strength",
    )
    gi_distance: float = control(
        1600.0,
        "Global Illumination",
        "Trace Distance",
        1,
        6000,
        "Maximum bounce distance in renderer units",
    )
    gi_fill: float = control(0.68, "Global Illumination", "Indirect Fill")
    gi_emission: float = control(2.1, "Global Illumination", "Light Spill", 0, 8)
    ao_strength: float = control(0.72, "Ambient Occlusion", "Strength", 0, 1)
    ao_distance: float = control(
        320.0,
        "Ambient Occlusion",
        "Radius",
        1,
        3000,
        "Occlusion radius in renderer units",
    )
    denoise_direct: float = control(0.78, "Denoising", "Direct Mix", 0, 1)
    denoise_bounce: float = control(1.0, "Denoising", "Bounce Mix", 0, 1)
    normal_weight: float = control(3.2, "Denoising", "Normal Weight", 0, 20)
    albedo_weight: float = control(5.0, "Denoising", "Albedo Weight", 0, 20)
    depth_weight: float = control(1.0, "Denoising", "Depth Weight", 0, 10)
    bloom_power: float = control(1.0, "Bloom", "Intensity")
    bloom_radius: float = control(1.0, "Bloom", "Radius Scale", 0.1, 4)
    bloom_inner: float = control(0.39, "Bloom", "Core", 0, 2)
    bloom_mid: float = control(0.32, "Bloom", "Near Halo", 0, 2)
    bloom_outer: float = control(0.24, "Bloom", "Far Halo", 0, 2)
    bloom_veil: float = control(0.13, "Bloom", "Veil", 0, 2)
    exposure: float = control(
        0.0,
        "Color Management",
        "Exposure (EV)",
        -6,
        6,
        "Applied before highlight roll-off",
    )
    saturation: float = control(1.0, "Color Management", "Saturation", 0, 2)
    shoulder: float = control(
        0.48,
        "Color Management",
        "Highlight Knee",
        0.01,
        0.99,
        "Linear brightness where highlight compression starts",
    )

    def __post_init__(self) -> None:
        for spec in fields(self):
            name = spec.name
            meta: Control = spec.metadata["control"]
            value = getattr(self, name)

            if isinstance(spec.default, tuple):
                if not isinstance(value, (list, tuple)) or len(value) != 3:
                    raise ValueError(f"{name} requires three numbers")
                xyz = tuple(meta.number(name, x) for x in value)
                if meta.low < 0 and math.hypot(*xyz) < 1.0e-6:
                    raise ValueError(f"{name} cannot be zero")
                object.__setattr__(self, name, xyz)
            elif type(spec.default) is int:
                if type(value) is not int:
                    raise ValueError(f"{name} requires an integer")
                meta.number(name, value)
            else:
                object.__setattr__(self, name, meta.number(name, value))

    def document(self) -> dict[str, object]:
        return {"version": 1, "settings": asdict(self)}

    @classmethod
    def parse(cls, doc: object) -> "Settings":
        if (
            not isinstance(doc, dict)
            or set(doc) != {"version", "settings"}
            or type(doc["version"]) is not int
            or doc["version"] != 1
            or not isinstance(doc["settings"], dict)
        ):
            raise ValueError("Expected a Luminous settings document (version 1)")
        values = doc["settings"]
        unknown = values.keys() - CONTROLS.keys()
        if unknown:
            raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
        return cls(**values)

    @classmethod
    def load(cls, path: Path) -> "Settings":
        return cls.parse(json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.document(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


CONTROLS: dict[str, Control] = {f.name: f.metadata["control"] for f in fields(Settings)}
DEFAULT = Settings()
PRESETS = {
    "Studio": DEFAULT,
    "Pearl": replace(
        DEFAULT,
        key_color=(1.0, 0.91, 0.81),
        key_size=0.45,
        fill_color=(0.34, 0.36, 0.44),
        rim_power=0.48,
        hair_primary=0.23,
        emission_power=0.58,
        bloom_power=0.6,
        saturation=0.8,
    ),
    "Neon": replace(
        DEFAULT,
        key_power=0.6,
        fill_power=0.52,
        rim_power=1.7,
        cyan_emission=(0.02, 1.35, 2.1),
        pink_emission=(2.3, 0.01, 0.52),
        bounce=1.5,
        hair_primary=0.55,
        bloom_power=1.35,
        saturation=1.2,
    ),
}
