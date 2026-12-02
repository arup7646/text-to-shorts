import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vgt.config import Config  # noqa: E402
from vgt.ffmpeg_tools import FFmpegError, ffmpeg_path  # noqa: E402
from vgt.models import Project, Scene, StylePreset, slugify  # noqa: E402
from vgt.pipeline import Pipeline  # noqa: E402
from vgt.providers import get_provider  # noqa: E402


def test_slugify():
    assert slugify("Hello, World!") == "hello-world"
    assert slugify("   ") == "job"


def test_style_preset_roundtrip():
    preset = StylePreset.from_dict({"name": "x", "steps": 12, "ken_burns": "bogus"})
    assert preset.steps == 12
    assert preset.ken_burns is True
    assert preset.camera_motion == "zoom_in"

    # legacy presets stored the motion name in `ken_burns`
    legacy = StylePreset.from_dict({"name": "y", "ken_burns": "pan_left"})
    assert legacy.ken_burns is True
    assert legacy.camera_motion == "pan_left"
    assert legacy.motion == "pan_left"

    still = StylePreset.from_dict({"name": "z", "ken_burns": False})
    assert still.motion == "none"

    lora = StylePreset.from_dict({"lora": [{"name": "foo", "weight": 0.4}]})
    assert lora.lora[0].name == "foo"
    assert "<lora:foo:0.4>" in lora.lora_tags()

    data = preset.to_dict()
    assert data["name"] == "x"
    assert data["camera_motion"] == "zoom_in"


def test_transition_aliases():
    from vgt.render import resolve_transition, transition_names

    assert resolve_transition("WipeLeft") == "wipeleft"
    assert resolve_transition("FadeGrayscale") == "fadegrays"
    assert resolve_transition("DreamyZoom") == "zoomin"
    assert resolve_transition("zoom_in_bottom_left") == "diagbl"
    assert resolve_transition("nope") == "fade"
    assert resolve_transition("none") == "none"
    assert "zoomin" in transition_names()


def test_sd_data_roundtrip():
    preset = StylePreset.from_dict(
        {
            "name": "cine",
            "model": "sd_xl",
            "prompt": "film still",
            "negative_prompt": "text",
            "steps": 30,
            "cfg_scale": 6.0,
            "seed": 42,
            "ken_burns": True,
            "camera_motion": "pan_left",
            "camera_motion_strength": 0.8,
            "lora": [{"name": "foo", "weight": 0.4}],
        }
    )
    data = preset.to_sd_data()
    assert data["negativePrompt"] == "text"
    assert data["cfgScale"] == 6.0
    assert data["cameraMotion"] == "pan_left"
    assert data["kenBurns"] is True

    again = StylePreset.from_sd_data(json.dumps(data))
    assert again.model == "sd_xl"
    assert again.negative_prompt == "text"
    assert again.camera_motion == "pan_left"
    assert again.camera_motion_strength == 0.8
    assert again.lora[0].name == "foo"

    wrapped = StylePreset.from_sd_data(
        {"name": "Wrapped", "sdData": json.dumps({"model": "m", "prompt": "p", "steps": 5})}
    )
    assert wrapped.name == "Wrapped" and wrapped.model == "m" and wrapped.steps == 5


def test_project_roundtrip(tmp_path):
    project = Project(
        name="n",
        slug="n",
        source_text="s",
        style=StylePreset(name="s"),
        scenes=[Scene(0, "t", "p")],
    )
    path = tmp_path / "p.json"
    project.save(str(path))
    loaded = Project.load(str(path))
    assert loaded.scenes[0].text == "t"
    assert loaded.style.name == "s"


def test_stub_script_provider():
    llm = get_provider("llm", {"provider": "stub"})
    result = llm.generate("One. Two. Three. Four.", scenes=2, max_chars=100)
    assert result["title"]
    assert len(result["scenes"]) == 2
    assert all(scene["image_prompt"] for scene in result["scenes"])


def test_llm_accepts_hosted_parsed_schema():
    from vgt.providers.llm import _normalize_scenes

    data = {
        "answer": "ok",
        "parsed": [
            {
                "imagesDescriptions": ["a wet street at night", "neon reflections"],
                "voiceoverDescription": "It rained all evening.",
            }
        ],
    }
    scenes = _normalize_scenes(data)
    assert scenes[0]["text"] == "It rained all evening."
    assert scenes[0]["image_prompt"] == "a wet street at night"

    flat = _normalize_scenes({"parsed": ["First line.", "Second line."]})
    assert [s["text"] for s in flat] == ["First line.", "Second line."]
    assert all(s["image_prompt"] for s in flat)


def test_stub_tts_writes_wav(tmp_path):
    tts = get_provider("tts", {"provider": "stub"})
    out = tmp_path / "a.wav"
    duration = tts.synthesize("hello there", str(out))
    assert out.exists() and out.stat().st_size > 1000
    assert duration > 0.5


def test_stub_image_writes_png(tmp_path):
    images = get_provider("images", {"provider": "stub"})
    preset = StylePreset(width=320, height=568, seed=1)
    out = tmp_path / "a.png"
    images.generate("a quiet street at night", preset, str(out))
    data = out.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_pipeline_end_to_end(tmp_path):
    try:
        ffmpeg_path()
    except FFmpegError:
        pytest.skip("ffmpeg not available")
    cfg = Config({}, tmp_path)
    cfg.data["project"].update(
        width=320, height=568, fps=12, workers=2,
        out_dir=str(tmp_path / "out"), work_dir=str(tmp_path / "work"),
    )
    cfg.data["script"]["scenes"] = 2
    pipeline = Pipeline(cfg)
    project = pipeline.run(
        "The sea is deep. It keeps its secrets well. Divers listen. The dark answers slowly.",
        name="smoke",
    )
    out = Path(project.out_path)
    assert out.exists() and out.stat().st_size > 10_000
    assert project.status == "done"
    assert len(project.scenes) == 2
    assert all(scene.duration > 0 for scene in project.scenes)

    result = subprocess.run(
        [ffmpeg_path(), "-hide_banner", "-i", str(out)],
        capture_output=True, text=True,
    )
    probe = result.stderr
    assert "Duration:" in probe
    assert "Video: h264" in probe
    assert "Audio: aac" in probe

    # second run must be a cache hit and keep the same output
    again = pipeline.run(
        "The sea is deep. It keeps its secrets well. Divers listen. The dark answers slowly.",
        name="smoke",
    )
    assert Path(again.out_path) == out
