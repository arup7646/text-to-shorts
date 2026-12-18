"""Configuration loading.

A job is described by one YAML file; every provider block is optional and the
defaults are offline (stub) providers, so `vgt run script.txt` produces a real
MP4 on a machine with nothing but ffmpeg installed.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

DEFAULTS: Dict[str, Any] = {
    "project": {
        "out_dir": "out",
        "work_dir": ".vgt",
        "fps": 30,
        "width": 1080,
        "height": 1920,
        "workers": 2,
        "cache": True,
        "keep_intermediate": True,
        "max_duration": None,
        "max_audio_speed": 2.0,
    },
    "style": {"name": "default"},
    "script": {
        "provider": "stub",
        "model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "scenes": 4,
        "max_chars_per_scene": 170,
        "system_prompt": (
            "You write narration for a vertical short video. Return strict JSON: "
            '{"title": str, "scenes": [{"text": str, "image_prompt": str}]}. '
            "text is spoken narration, 1-3 sentences. image_prompt describes one "
            "concrete visual moment with no text, no logos, no people's names."
        ),
    },
    "images": {
        "provider": "stub",
        "base_url": "http://127.0.0.1:7860",
        "model": "",
        "api_key_env": "OPENAI_API_KEY",
        "timeout": 180,
    },
    "tts": {
        "provider": "stub",
        "voice": "default",
        "api_key_env": "ELEVENLABS_API_KEY",
        "speed": 1.0,
        "stability": 0.5,
        "similarity_boost": 0.75,
        "volume": 1.0,
        "piper_model": "",
    },
    "music": {"path": None, "volume": 0.12, "voice_volume": 1.0},
    "title": {
        "enabled": True,
        "text": None,
        "font": None,
        "size": 64,
        "color": "white",
        "stroke": 3,
        "stroke_color": "black",
        "x": 0.5,
        "y": 0.10,
    },
    "captions": {
        "enabled": True,
        "font": None,
        "size": 54,
        "color": "white",
        "stroke": 3,
        "stroke_color": "black",
        "y": 0.78,
        "max_chars": 34,
    },
    "transitions": {"type": "fade", "duration": 0.35},
    "render": {
        "crf": 20,
        "preset": "veryfast",
        "audio_bitrate": "192k",
        "scene_padding": 0.35,
        "min_scene_duration": 1.2,
    },
}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class Config:
    def __init__(self, data: Dict[str, Any], base_dir: Optional[Path] = None):
        self.data = deep_merge(DEFAULTS, data or {})
        self.base_dir = Path(base_dir or os.getcwd())
        self.stdout_json = bool(self.data.get("json", False))

    # -- convenience accessors -------------------------------------------------
    def section(self, name: str) -> Dict[str, Any]:
        return self.data.get(name) or {}

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def fps(self) -> int:
        return int(self.get("project.fps", 30))

    @property
    def width(self) -> int:
        return int(self.get("project.width", 1080))

    @property
    def height(self) -> int:
        return int(self.get("project.height", 1920))

    @property
    def size(self):
        return (self.width, self.height)

    def path(self, value: Optional[str]) -> Optional[Path]:
        if not value:
            return None
        p = Path(os.path.expanduser(str(value)))
        return p if p.is_absolute() else (self.base_dir / p)

    @classmethod
    def load(cls, path: Optional[str]) -> "Config":
        if not path:
            return cls({}, Path.cwd())
        p = Path(path).expanduser().resolve()
        with open(p, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls(data, p.parent)


def load_style(path_or_name: str, styles_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load a style preset from a YAML file, or by name from a styles dir."""
    p = Path(path_or_name).expanduser()
    if p.suffix in (".yaml", ".yml") and p.exists():
        with open(p, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    if styles_dir:
        for ext in (".yaml", ".yml"):
            candidate = Path(styles_dir) / f"{path_or_name}{ext}"
            if candidate.exists():
                with open(candidate, encoding="utf-8") as fh:
                    return yaml.safe_load(fh) or {}
    return {"name": path_or_name}
