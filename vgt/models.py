"""Typed model objects shared by every stage of the pipeline."""
from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


MOTIONS = ("zoom_in", "zoom_out", "pan_left", "pan_right", "none")


def slugify(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return (s[:max_len].rstrip("-") or "job")


@dataclass
class StylePreset:
    """Mirrors the per-style render/denoise parameters a generator holds.

    The field names intentionally match what a diffusion backend needs, so a
    preset is portable between local and hosted image providers.
    """

    name: str = "default"
    prompt: str = ""
    negative_prompt: str = ""
    model: str = ""
    lora: Optional[str] = None
    lora_weight: float = 0.7
    steps: int = 28
    cfg_scale: float = 6.5
    seed: Optional[int] = None
    width: int = 1024
    height: int = 1536
    ken_burns: str = "zoom_in"
    camera_motion: str = "slow"
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StylePreset":
        known = {f.name for f in dataclasses.fields(cls)}
        kwargs = {k: v for k, v in (data or {}).items() if k in known and k != "extra"}
        extra = {k: v for k, v in (data or {}).items() if k not in known}
        preset = cls(**kwargs)
        preset.extra.update(extra)
        if preset.ken_burns not in MOTIONS:
            preset.ken_burns = "zoom_in"
        return preset

    def to_dict(self) -> Dict[str, Any]:
        out = dataclasses.asdict(self)
        out.update(out.pop("extra") or {})
        return out

    def image_prompt(self, scene_prompt: str) -> str:
        parts = [p.strip() for p in (scene_prompt, self.prompt) if p and p.strip()]
        return ", ".join(parts)


@dataclass
class Scene:
    index: int
    text: str
    image_prompt: str
    image_path: Optional[str] = None
    audio_path: Optional[str] = None
    clip_path: Optional[str] = None
    duration: float = 0.0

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
