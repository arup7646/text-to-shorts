"""Typed model objects shared by every stage of the pipeline.

The style schema mirrors the one a hosted generator stores per preset:
model, LoRA stack, steps, CFG, seed, negative prompt, size, Ken Burns toggle
and camera motion + strength. Presets round-trip both as snake_case YAML and as
the camelCase `sdData` object the hosted app uses. Old presets that stored the
motion name in `ken_burns: zoom_in` still load.
"""
from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

MOTIONS = (
    "zoom_in",
    "zoom_out",
    "pan_left",
    "pan_right",
    "pan_up",
    "pan_down",
    "none",
)

EFFECTS = ("none", "warm", "cool", "mono", "vignette", "grain", "contrast")

_MOTION_ALIASES = {
    "zoomin": "zoom_in",
    "zoominin": "zoom_in",
    "inch": "zoom_in",
    "zoomout": "zoom_out",
    "out": "zoom_out",
    "panleft": "pan_left",
    "lefttoright": "pan_left",
    "left": "pan_left",
    "slideleft": "pan_left",
    "panright": "pan_right",
    "righttoleft": "pan_right",
    "right": "pan_right",
    "slideright": "pan_right",
    "panup": "pan_up",
    "uptodown": "pan_up",
    "up": "pan_up",
    "pandown": "pan_down",
    "downtoup": "pan_down",
    "down": "pan_down",
    "none": "none",
    "still": "none",
    "static": "none",
}


def resolve_motion(name: Any, default: str = "zoom_in") -> str:
    """Normalise app/legacy motion names (zoomIn, panLeft, ...) to MOTIONS."""
    raw = str(name or "").strip()
    if not raw:
        return default
    if raw in MOTIONS:
        return raw
    key = "".join(ch for ch in raw.lower() if ch.isalnum())
    return _MOTION_ALIASES.get(key, default)


def slugify(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return (s[:max_len].rstrip("-") or "job")


@dataclass
class Lora:
    name: str = ""
    weight: float = 0.7

    @classmethod
    def coerce(cls, value: Any) -> "Lora":
        if isinstance(value, Lora):
            return value
        if isinstance(value, str):
            return cls(name=value)
        if isinstance(value, dict):
            return cls(
                name=str(value.get("name") or value.get("lora") or ""),
                weight=float(value.get("weight", value.get("lora_weight", 0.7))),
            )
        return cls()


@dataclass
class StylePreset:
    """Per-style diffusion and motion parameters (portable across backends)."""

    name: str = "default"
    model: str = ""
    prompt: str = ""
    negative_prompt: str = ""
    steps: int = 28
    cfg_scale: float = 6.5
    seed: int = -1
    width: int = 1024
    height: int = 1536
    lora: List[Lora] = field(default_factory=list)
    ken_burns: bool = True
    camera_motion: str = "zoom_in"
    camera_motion_strength: float = 1.0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def motion(self) -> str:
        return self.camera_motion if self.ken_burns else "none"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StylePreset":
        data = dict(data or {})
        known = {f.name for f in dataclasses.fields(cls)}
        extra = {k: v for k, v in data.items() if k not in known}

        # legacy: `ken_burns` used to name the motion itself
        ken_burns = data.get("ken_burns", True)
        motion = data.get("camera_motion")
        if isinstance(ken_burns, str):
            if ken_burns == "none":
                ken_burns = False
            elif ken_burns in MOTIONS:
                motion = motion or ken_burns
                ken_burns = True

        raw_lora = data.get("lora") or data.get("loras") or []
        if isinstance(raw_lora, (str, dict)):
            raw_lora = [raw_lora]
        loras = [Lora.coerce(item) for item in raw_lora if item]

        seed = data.get("seed", -1)
        seed = -1 if seed is None else int(seed)

        preset = cls(
            name=str(data.get("name") or "default"),
            model=str(data.get("model") or ""),
            prompt=str(data.get("prompt") or ""),
            negative_prompt=str(data.get("negative_prompt") or ""),
            steps=int(data.get("steps", 28) or 28),
            cfg_scale=float(data.get("cfg_scale", 6.5) or 6.5),
            seed=seed,
            width=int(data.get("width", 1024) or 1024),
            height=int(data.get("height", 1536) or 1536),
            lora=loras,
            ken_burns=bool(ken_burns),
            camera_motion=str(motion or "zoom_in"),
            camera_motion_strength=float(data.get("camera_motion_strength", 1.0) or 1.0),
            extra=extra,
        )
        preset.camera_motion = resolve_motion(preset.camera_motion)
        return preset

    def to_dict(self) -> Dict[str, Any]:
        out = dataclasses.asdict(self)
        out["lora"] = [{"name": l.name, "weight": l.weight} for l in self.lora]
        out.update(out.pop("extra") or {})
        return out

    def image_prompt(self, scene_prompt: str) -> str:
        parts = [p.strip() for p in (scene_prompt, self.prompt) if p and p.strip()]
        return ", ".join(parts)

    def lora_tags(self) -> str:
        return "".join(f" <lora:{l.name}:{l.weight}>" for l in self.lora if l.name)

    # -- the app's sdData object uses camelCase -------------------------------
    def to_sd_data(self) -> Dict[str, Any]:
        """Serialise to the camelCase object the hosted app stores per style."""
        return {
            "id": str(self.extra.get("id") or self.name),
            "name": self.name,
            "model": self.model,
            "prompt": self.prompt,
            "negativePrompt": self.negative_prompt,
            "steps": self.steps,
            "cfgScale": self.cfg_scale,
            "seed": self.seed,
            "width": self.width,
            "height": self.height,
            "lora": [{"name": l.name, "weight": l.weight} for l in self.lora],
            "kenBurns": self.ken_burns,
            "cameraMotion": self.camera_motion,
            "cameraMotionStrength": self.camera_motion_strength,
        }

    @classmethod
    def from_sd_data(cls, data: Any) -> "StylePreset":
        """Load a style from the app's sdData JSON/object (snake or camel keys)."""
        if isinstance(data, str):
            data = json.loads(data or "{}")
        data = dict(data or {})
        outer_name = data.get("name")
        # accept a full style object that nests the parameters in `sdData`
        if isinstance(data.get("sdData"), (str, dict)) and not any(
            data.get(k) for k in ("model", "prompt", "steps")
        ):
            nested = data["sdData"]
            if isinstance(nested, str):
                nested = json.loads(nested or "{}")
            data = dict(nested)
            if outer_name:
                data.setdefault("name", outer_name)
        mapped = {
            "name": data.get("name"),
            "model": data.get("model"),
            "prompt": data.get("prompt"),
            "negative_prompt": data.get("negativePrompt", data.get("negative_prompt")),
            "steps": data.get("steps"),
            "cfg_scale": data.get("cfgScale", data.get("cfg_scale")),
            "seed": data.get("seed"),
            "width": data.get("width"),
            "height": data.get("height"),
            "lora": data.get("lora"),
            "ken_burns": data.get("kenBurns", data.get("ken_burns")),
            "camera_motion": data.get("cameraMotion", data.get("camera_motion")),
            "camera_motion_strength": data.get(
                "cameraMotionStrength", data.get("camera_motion_strength")
            ),
            "id": data.get("id"),
        }
        mapped = {k: v for k, v in mapped.items() if v is not None}
        preset = cls.from_dict(mapped)
        if "id" in data and data["id"] is not None:
            preset.extra.setdefault("id", data["id"])
        return preset


@dataclass
class Scene:
    index: int
    text: str
    image_prompt: str
    image_path: Optional[str] = None
    audio_path: Optional[str] = None
    clip_path: Optional[str] = None
    duration: float = 0.0
    # per-scene overrides; empty means "use the style default"
    motion: str = ""
    transition: str = ""
    effect: str = ""
    keyword: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Scene":
        return cls(**{k: v for k, v in data.items() if k in
                      {f.name for f in dataclasses.fields(cls)}})


@dataclass
class Project:
    name: str
    slug: str
    source_text: str
    style: StylePreset
    scenes: List[Scene] = field(default_factory=list)
    title: str = ""
    music_path: Optional[str] = None
    out_path: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    status: str = "new"

    def to_dict(self) -> Dict[str, Any]:
        data = dataclasses.asdict(self)
        data["scenes"] = [s.to_dict() if isinstance(s, Scene) else s for s in self.scenes]
        data["style"] = self.style.to_dict() if isinstance(self.style, StylePreset) else self.style
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Project":
        data = dict(data)
        data["style"] = StylePreset.from_dict(data.get("style") or {})
        data["scenes"] = [Scene.from_dict(s) for s in data.get("scenes") or []]
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "Project":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
