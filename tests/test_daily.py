import json
import os
import random
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import daily_short as daily  # noqa: E402
from scripts.topics import TOPIC_BANK  # noqa: E402
from vgt.cli import _apply_overrides, build_parser  # noqa: E402
from vgt.config import Config, load_style  # noqa: E402
from vgt.ffmpeg_tools import FFmpegError, ffmpeg_path, probe_duration  # noqa: E402
from vgt.pipeline import Pipeline, estimate_span  # noqa: E402
from vgt.providers.images import nvidia_image_size, openai_image_size  # noqa: E402


def test_cartoon_style_favors_2d():
    style = load_style("cartoon", ROOT / "vgt" / "styles")
    assert style["name"] == "cartoon"
    assert "2D cartoon" in style["prompt"]
    assert "photorealistic" in style["negative_prompt"]
    assert (style["width"], style["height"]) == (1024, 1536)


def test_openai_image_size_normalization():
    assert openai_image_size("gpt-image-1", 832, 1216) == "1024x1536"
    assert openai_image_size("gpt-image-1", 1024, 1536) == "1024x1536"
    assert openai_image_size("gpt-image-1", 1920, 1080) == "1536x1024"
    assert openai_image_size("gpt-image-1", 900, 900) == "1024x1024"
    assert openai_image_size("dall-e-3", 1024, 1536) == "1024x1792"
    assert openai_image_size("dall-e-2", 1024, 1536) == "1024x1024"


def test_nvidia_image_size_fits_hosted_budget():
    assert nvidia_image_size(1024, 1536) == (832, 1248)
    assert nvidia_image_size(1080, 1920) == (768, 1360)
    assert nvidia_image_size(720, 1280) == (720, 1280)
    for width, height in ((1024, 1536), (1080, 1920), (1536, 1024), (1024, 1024)):
        out_w, out_h = nvidia_image_size(width, height)
        assert out_w * out_h <= 1_062_400
        assert out_w % 16 == 0 and out_h % 16 == 0


def test_estimate_span():
    assert estimate_span([10.0, 10.0], {"type": "fade", "duration": 1.0}) == 19.0
    assert estimate_span([10.0, 10.0], {"type": "none"}) == 20.0
    assert estimate_span([10.0], {"type": "fade"}) == 10.0


def test_offline_scripts_fit_word_budget():
    for topic in TOPIC_BANK:
        script = daily.offline_script(topic)
        count = daily.word_count(script)
        assert 120 <= count <= 150, (topic, count)
        assert script[-1] in ".!?", (topic, script[-20:])
        assert topic in script


def test_topic_bank_is_large_and_unique():
    assert len(TOPIC_BANK) >= 180
    normalized = [daily._normalize_topic(topic) for topic in TOPIC_BANK]
    assert len(set(normalized)) == len(normalized)
    assert all(daily.word_count(topic) <= 20 for topic in TOPIC_BANK)


def test_topic_rotation_avoids_recent_repeats(tmp_path):
    state_path = tmp_path / "topics.json"
    state = daily.load_state(state_path)
    used = []
    start = date(2026, 1, 1)
    for offset in range(30):
        day = start + timedelta(days=offset)
        topic = daily.pick_topic(state, day, rng=random.Random(offset))
        assert not daily.is_recent_duplicate(topic, state, day)
        daily.record_topic(
            state_path,
            state,
            topic=topic,
            slug=f"s{offset}",
            title=topic,
            style="cartoon",
            video=f"out/s{offset}.mp4",
            today=day,
        )
        used.append(topic)
    assert len(set(used)) == 30


def test_pick_topic_ignores_records_outside_window():
    today = date(2026, 6, 1)
    records = [
        {
            "date": (today - timedelta(days=offset + 1)).isoformat(),
            "topic": topic,
        }
        for offset, topic in enumerate(TOPIC_BANK)
    ]
    state = {"version": 1, "topics": records}
    picked = daily.pick_topic(state, today, rng=random.Random(0))
    # Only topics used more than 180 days ago are eligible again.
    assert picked in TOPIC_BANK[180:]


def test_topic_state_dedupes_and_records(tmp_path):
    state_path = tmp_path / "topics.json"
    state = daily.load_state(state_path)
    assert state["topics"] == []

    first = daily.pick_topic(state, date(2026, 1, 1), rng=random.Random(0))
    daily.record_topic(
        state_path,
        state,
        topic=first,
        slug="first",
        title="First",
        style="cartoon",
        video="out/first.mp4",
        today=date(2026, 1, 1),
    )
    loaded = daily.load_state(state_path)
    assert len(loaded["topics"]) == 1
    assert daily.is_recent_duplicate(first, loaded, date(2026, 1, 2))
    assert not daily.is_recent_duplicate(
        first, loaded, date(2027, 12, 31), repeat_after_days=180
    )

    second = daily.pick_topic(loaded, date(2026, 1, 2), rng=random.Random(0))
    assert second != first


def test_trim_to_max_words_keeps_complete_sentences():
    text = "First complete sentence. Second complete sentence. Third complete sentence."
    trimmed = daily.trim_to_max_words(text, 4)
    assert trimmed == "First complete sentence."
    assert daily.word_count(trimmed) <= 4


def test_openai_runtime_config_sets_base_url(tmp_path, monkeypatch):
    base = yaml.safe_load((ROOT / "config" / "daily.yaml").read_text())
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    cfg = daily.build_runtime_config(
        base,
        out_dir=tmp_path / "out",
        work_dir=tmp_path / "work",
        max_duration=None,
        image_provider="openai",
        tts_provider="espeak",
        image_model=None,
        tts_voice=None,
    )
    assert cfg["images"]["base_url"] == "https://api.openai.com/v1"
    assert cfg["images"]["model"] == "gpt-image-1"

    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example/v1/")
    cfg = daily.build_runtime_config(
        base,
        out_dir=tmp_path / "out",
        work_dir=tmp_path / "work",
        max_duration=None,
        image_provider="openai",
        tts_provider="espeak",
        image_model=None,
        tts_voice=None,
    )
    assert cfg["images"]["base_url"] == "https://proxy.example/v1"


def test_openai_image_provider_uses_configured_base_url(tmp_path, monkeypatch):
    import base64
    from types import SimpleNamespace

    from vgt.providers import images as image_providers

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"data": [{"b64_json": base64.b64encode(b"image").decode()}]}

    class FakeRequests:
        def __init__(self):
            self.calls = []

        def post(self, url, headers=None, json=None, timeout=None):
            self.calls.append((url, json))
            return FakeResponse()

    fake = FakeRequests()
    monkeypatch.setattr(image_providers, "_requests", lambda: fake)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    provider = image_providers.OpenAIImages(
        {"base_url": "https://api.openai.com/v1", "model": "gpt-image-1"}
    )
    out = tmp_path / "frame.png"
    provider.generate(
        "a cartoon cat",
        SimpleNamespace(width=1024, height=1536),
        str(out),
    )
    assert fake.calls[0][0] == "https://api.openai.com/v1/images/generations"
    assert fake.calls[0][1]["size"] == "1024x1536"
    assert out.read_bytes() == b"image"


def test_nvidia_image_provider_request_and_payload(tmp_path, monkeypatch):
    import base64
    from types import SimpleNamespace

    from vgt.providers import images as image_providers

    encoded = base64.b64encode(b"jpeg-bytes").decode()

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"artifacts": [{"base64": encoded, "finishReason": "SUCCESS"}]}

    class FakeRequests:
        def __init__(self):
            self.calls = []

        def post(self, url, headers=None, json=None, timeout=None):
            self.calls.append((url, headers, json, timeout))
            return FakeResponse()

    fake = FakeRequests()
    monkeypatch.setattr(image_providers, "_requests", lambda: fake)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    provider = image_providers.NvidiaImages(
        {
            "api_key_env": "NVIDIA_API_KEY",
            "base_url": "https://ai.api.nvidia.com/v1/genai",
            "model": "black-forest-labs/flux.2-klein-4b",
        }
    )
    preset = SimpleNamespace(width=1024, height=1536, steps=28, cfg_scale=7.0)
    out = tmp_path / "frame.png"
    provider.generate("a cartoon cat", preset, str(out))
    url, headers, body, _ = fake.calls[0]
    assert url == "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.2-klein-4b"
    assert headers["Authorization"] == "Bearer nvapi-test"
    assert body["prompt"] == "a cartoon cat"
    assert (body["width"], body["height"]) == (832, 1248)
    assert body["steps"] == 4
    assert body["cfg_scale"] == 1.0
    assert "seed" not in body
    assert out.read_bytes() == b"jpeg-bytes"

    provider = image_providers.NvidiaImages(
        {
            "api_key_env": "NVIDIA_API_KEY",
            "base_url": "https://ai.api.nvidia.com/v1/genai",
            "model": "black-forest-labs/flux-3-image-klein",
        }
    )
    provider.generate("a cartoon cat", preset, str(tmp_path / "frame3.png"))
    _, _, body, _ = fake.calls[1]
    assert body["steps"] == 28
    assert body["cfg_scale"] == 7.0
    assert (body["width"], body["height"]) == (832, 1248)


def test_pollinations_classic_provider_request(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vgt.providers import images as image_providers

    monkeypatch.setattr(image_providers, "_POLLINATIONS_NEXT", 0.0)
    monkeypatch.delenv("POLLINATIONS_API_KEY", raising=False)

    class FakeResponse:
        status_code = 200
        headers = {"content-type": "image/jpeg"}
        content = b"pollinations-jpeg" * 100
        text = ""

    class FakeRequests:
        def __init__(self):
            self.calls = []

        def get(self, url, params=None, timeout=None):
            self.calls.append((url, params, timeout))
            return FakeResponse()

    fake = FakeRequests()
    monkeypatch.setattr(image_providers, "_requests", lambda: fake)
    trims = []
    monkeypatch.setattr(
        image_providers, "_trim_pollinations_branding", lambda path: trims.append(path)
    )
    provider = image_providers.PollinationsImages({"min_interval": 0, "model": "flux"})
    preset = SimpleNamespace(width=832, height=1248, seed=42)
    out = tmp_path / "frame.png"
    provider.generate("a cartoon cat", preset, str(out))
    url, params, _ = fake.calls[0]
    assert url.startswith("https://image.pollinations.ai/prompt/")
    assert params["width"] == 832 and params["height"] == 1248
    assert params["seed"] == 42
    assert "model" not in params  # classic serves sana and refuses unknown models
    assert out.read_bytes() == FakeResponse.content
    assert trims == [str(out)]


def test_pollinations_keyed_provider_request(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vgt.providers import images as image_providers

    class FakeResponse:
        status_code = 200
        headers = {"content-type": "image/jpeg"}
        content = b"keyed-jpeg" * 200
        text = ""

    class FakeRequests:
        def __init__(self):
            self.calls = []

        def get(self, url, params=None, timeout=None, headers=None):
            self.calls.append((url, params, headers))
            return FakeResponse()

    fake = FakeRequests()
    monkeypatch.setattr(image_providers, "_requests", lambda: fake)
    trims = []
    monkeypatch.setattr(
        image_providers, "_trim_pollinations_branding", lambda path: trims.append(path)
    )
    monkeypatch.setenv("POLLINATIONS_API_KEY", "sk-test")
    monkeypatch.setenv("POLLINATIONS_IMAGE_MODEL", "black-forest-labs/flux.1-schnell")
    provider = image_providers.PollinationsImages({"model": "flux"})
    preset = SimpleNamespace(width=832, height=1248, seed=7)
    out = tmp_path / "keyed.jpg"
    provider.generate("a cartoon cat", preset, str(out))
    url, params, headers = fake.calls[0]
    assert url.startswith("https://gen.pollinations.ai/image/")
    assert headers["Authorization"] == "Bearer sk-test"
    assert params["model"] == "black-forest-labs/flux.1-schnell"
    assert params["width"] == 832 and params["height"] == 1248 and params["seed"] == 7
    assert out.read_bytes() == FakeResponse.content
    assert trims == []  # keyed images carry no wordmark


def test_pollinations_seed_fits_api_range():
    import hashlib
    from types import SimpleNamespace

    from vgt.providers import images as image_providers

    prompt = None
    for i in range(1, 100):
        candidate = f"seed range probe {i}"
        if int(hashlib.sha256(candidate.encode()).hexdigest()[:8], 16) > 2_147_483_647:
            prompt = candidate
            break
    assert prompt is not None
    seed = image_providers.PollinationsImages._seed(prompt, SimpleNamespace(seed=-1))
    assert 0 <= seed <= 2_147_483_647
    assert (
        image_providers.PollinationsImages._seed(
            "x", SimpleNamespace(seed=5_000_000_000)
        )
        == 2_147_483_647
    )


def test_pollinations_error_includes_field_errors():
    from vgt.providers import images as image_providers

    class Response:
        status_code = 400
        text = ""

        def json(self):
            return {
                "error": {
                    "code": "BAD_REQUEST",
                    "message": "Query parameter validation failed",
                    "details": {
                        "fieldErrors": {
                            "seed": ["Too big: expected number to be <=2147483647"]
                        }
                    },
                }
            }

    text = image_providers._pollinations_error(Response())
    assert "seed" in text and "2147483647" in text


def test_pollinations_classic_retries_free_limit(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vgt.providers import images as image_providers

    monkeypatch.setattr(image_providers, "_POLLINATIONS_NEXT", 0.0)
    monkeypatch.delenv("POLLINATIONS_API_KEY", raising=False)
    monkeypatch.setattr(image_providers, "_trim_pollinations_branding", lambda path: None)

    class Limited:
        status_code = 402
        headers = {"content-type": "application/json", "retry-after": "0"}
        content = b""
        text = ""

        def json(self):
            return {
                "status": 402,
                "error": {
                    "code": "FREE_LIMIT",
                    "message": "Free limit reached: 1 image every 45 seconds per network.",
                },
            }

    class Ok:
        status_code = 200
        headers = {"content-type": "image/jpeg"}
        content = b"after-wait" * 200
        text = ""

    class FakeRequests:
        def __init__(self):
            self.calls = 0

        def get(self, url, params=None, timeout=None):
            self.calls += 1
            return Limited() if self.calls == 1 else Ok()

    fake = FakeRequests()
    monkeypatch.setattr(image_providers, "_requests", lambda: fake)
    provider = image_providers.PollinationsImages({"min_interval": 0, "attempts": 2})
    out = tmp_path / "retry.jpg"
    provider.generate(
        "a cartoon cat", SimpleNamespace(width=832, height=1248, seed=1), str(out)
    )
    assert fake.calls == 2
    assert out.read_bytes() == Ok.content


def test_pollinations_exhausted_free_limit_is_not_retryable(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pytest

    from vgt.providers import images as image_providers
    from vgt.providers.base import ProviderError

    monkeypatch.setattr(image_providers, "_POLLINATIONS_NEXT", 0.0)
    monkeypatch.delenv("POLLINATIONS_API_KEY", raising=False)

    class Limited:
        status_code = 402
        headers = {"retry-after": "0"}
        content = b""
        text = '{"status":402,"error":{"code":"FREE_LIMIT","message":"Free limit reached"}}'

        def json(self):
            return {
                "status": 402,
                "error": {"code": "FREE_LIMIT", "message": "Free limit reached"},
            }

    class FakeRequests:
        def get(self, url, params=None, timeout=None):
            return Limited()

    monkeypatch.setattr(image_providers, "_requests", lambda: FakeRequests())
    provider = image_providers.PollinationsImages({"min_interval": 0, "attempts": 1})
    with pytest.raises(ProviderError) as excinfo:
        provider.generate(
            "a cartoon cat",
            SimpleNamespace(width=832, height=1248, seed=1),
            str(tmp_path / "x.jpg"),
        )
    assert "FREE_LIMIT" in str(excinfo.value)
    assert excinfo.value.retryable is False


def test_retry_skips_non_retryable_provider_error():
    import pytest

    from vgt import pipeline
    from vgt.providers.base import ProviderError

    calls = []

    def failing():
        calls.append(1)
        raise ProviderError("nope", retryable=False)

    with pytest.raises(ProviderError):
        pipeline._retry(failing, attempts=3, delay=0)
    assert len(calls) == 1


def test_nvidia_falls_back_to_pollinations_on_filter(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vgt.providers import images as image_providers

    monkeypatch.setattr(image_providers, "_POLLINATIONS_NEXT", 0.0)

    class NvidiaResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"artifacts": [{"finishReason": "CONTENT_FILTERED", "base64": ""}]}

    class PollinationsResponse:
        status_code = 200
        headers = {"content-type": "image/jpeg"}
        content = b"fallback-jpeg" * 100
        text = ""

    class FakeRequests:
        def __init__(self):
            self.posts = 0
            self.gets = 0
            self.get_calls = []

        def post(self, url, headers=None, json=None, timeout=None):
            self.posts += 1
            return NvidiaResponse()

        def get(self, url, params=None, timeout=None):
            self.gets += 1
            self.get_calls.append((url, params))
            return PollinationsResponse()

    fake = FakeRequests()
    monkeypatch.setattr(image_providers, "_requests", lambda: fake)
    monkeypatch.setattr(image_providers, "_trim_pollinations_branding", lambda path: None)
    monkeypatch.delenv("POLLINATIONS_API_KEY", raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    provider = image_providers.NvidiaImages(
        {
            "api_key_env": "NVIDIA_API_KEY",
            "base_url": "https://ai.api.nvidia.com/v1/genai",
            "model": "black-forest-labs/flux.2-klein-4b",
            "fallback": "pollinations",
            "min_interval": 0,
        }
    )
    preset = SimpleNamespace(width=1024, height=1536, steps=28, cfg_scale=7.0, seed=5)
    first = tmp_path / "first.png"
    provider.generate("a cartoon cat", preset, str(first))
    assert first.read_bytes() == PollinationsResponse.content
    assert fake.posts == 1
    assert fake.gets == 1
    assert fake.get_calls[0][0].startswith("https://image.pollinations.ai/prompt/")

    second = tmp_path / "second.png"
    provider.generate("a cartoon dog", preset, str(second))
    assert second.read_bytes() == PollinationsResponse.content
    assert fake.posts == 1  # NIM is skipped after the first rejection
    assert fake.gets == 2


def test_trim_pollinations_branding_crops_bottom_strip(tmp_path, monkeypatch):
    from vgt.providers import images as image_providers

    path = tmp_path / "scene.jpg"
    path.write_bytes(b"jpeg")

    calls = []

    def fake_run(argv, check=False, timeout=None):
        calls.append(argv)
        # ffmpeg writes its output to the last argument, the temp file
        open(argv[-1], "wb").write(b"cropped")

    monkeypatch.setattr(image_providers, "ffmpeg_path", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(image_providers.subprocess, "run", fake_run)
    image_providers._trim_pollinations_branding(str(path))
    assert path.read_bytes() == b"cropped"
    assert "crop=iw:trunc(ih*0.94/2)*2:0:0" in calls[0]


def test_trim_pollinations_branding_skips_without_ffmpeg(tmp_path, monkeypatch):
    from vgt.providers import images as image_providers

    path = tmp_path / "scene.jpg"
    path.write_bytes(b"jpeg")
    monkeypatch.setattr(image_providers, "ffmpeg_path", lambda: "")
    image_providers._trim_pollinations_branding(str(path))
    assert path.read_bytes() == b"jpeg"


def test_nvidia_provider_resolution_and_runtime_config(tmp_path, monkeypatch):
    for key in (
        "OPENAI_API_KEY",
        "NVIDIA_API_KEY",
        "POLLINATIONS_API_KEY",
        "POLLINATIONS_IMAGE_MODEL",
        "REPLICATE_API_TOKEN",
        "REPLICATE_VERSION",
        "NVIDIA_SCRIPT_MODEL",
        "NVIDIA_IMAGE_MODEL",
        "NVIDIA_IMAGE_BASE_URL",
        "NVIDIA_IMAGE_FALLBACK",
    ):
        monkeypatch.delenv(key, raising=False)
    assert daily.resolve_llm_mode("auto") == "offline"
    assert daily.resolve_image_provider("auto") == "stub"

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    assert daily.resolve_llm_mode("auto") == "nvidia"
    assert daily.resolve_image_provider("auto") == "nvidia"
    assert daily._script_model(None, "nvidia") == "qwen/qwen4-35b-a3b"

    base = yaml.safe_load((ROOT / "config" / "daily.yaml").read_text())
    cfg = daily.build_runtime_config(
        base,
        out_dir=tmp_path / "out",
        work_dir=tmp_path / "work",
        max_duration=None,
        image_provider="nvidia",
        tts_provider="espeak",
        image_model=None,
        tts_voice=None,
    )
    assert cfg["images"]["provider"] == "nvidia"
    assert cfg["images"]["model"] == "black-forest-labs/flux.2-klein-4b"
    assert cfg["images"]["api_key_env"] == "NVIDIA_API_KEY"
    assert cfg["images"]["base_url"] == "https://ai.api.nvidia.com/v1/genai"
    assert cfg["images"]["fallback"] == "pollinations"

    monkeypatch.setenv("NVIDIA_IMAGE_MODEL", "black-forest-labs/flux-3-image-klein")
    monkeypatch.setenv("NVIDIA_IMAGE_BASE_URL", "https://example.test/v1/genai/")
    monkeypatch.setenv("NVIDIA_IMAGE_FALLBACK", "none")
    cfg = daily.build_runtime_config(
        base,
        out_dir=tmp_path / "out",
        work_dir=tmp_path / "work",
        max_duration=None,
        image_provider="nvidia",
        tts_provider="espeak",
        image_model=None,
        tts_voice=None,
    )
    assert cfg["images"]["model"] == "black-forest-labs/flux-3-image-klein"
    assert cfg["images"]["base_url"] == "https://example.test/v1/genai"
    assert "fallback" not in cfg["images"]

    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setenv("POLLINATIONS_API_KEY", "sk-test")
    assert daily.resolve_image_provider("auto") == "pollinations"
    cfg = daily.build_runtime_config(
        base,
        out_dir=tmp_path / "out",
        work_dir=tmp_path / "work",
        max_duration=None,
        image_provider="pollinations",
        tts_provider="espeak",
        image_model=None,
        tts_voice=None,
    )
    assert cfg["images"]["provider"] == "pollinations"
    assert cfg["images"]["model"] == "flux"
    assert cfg["images"]["api_key_env"] == "POLLINATIONS_API_KEY"

    monkeypatch.setenv("POLLINATIONS_IMAGE_MODEL", "flux.2-klein-4b")
    cfg = daily.build_runtime_config(
        base,
        out_dir=tmp_path / "out",
        work_dir=tmp_path / "work",
        max_duration=None,
        image_provider="pollinations",
        tts_provider="espeak",
        image_model=None,
        tts_voice=None,
    )
    assert cfg["images"]["model"] == "flux.2-klein-4b"


def test_nvidia_script_provider_request(monkeypatch):
    import requests

    for key in (
        "OPENAI_API_KEY",
        "OPENAI_SCRIPT_MODEL",
        "OPENAI_BASE_URL",
        "NVIDIA_SCRIPT_MODEL",
        "NVIDIA_SCRIPT_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")

    sentence = "This silly robot serves coffee with a grin."
    content = json.dumps(
        {
            "title": "Coffee Robot",
            "script": " ".join([sentence] * 16),
            "description": "A funny robot short.",
            "tags": ["funny", "robot"],
        }
    )
    calls = []

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": content}}]}

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append((url, headers, json, timeout))
        return FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    result = daily.generate_script("a robot barista", "cartoon", llm="auto")
    assert result["source"] == "nvidia"
    assert result["title"] == "Coffee Robot"
    assert 120 <= daily.word_count(result["script"]) <= 150
    url, headers, body, _ = calls[0]
    assert url == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert headers["Authorization"] == "Bearer nvapi-test"
    assert body["model"] == "qwen/qwen4-35b-a3b"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 1500


def test_script_retries_when_over_word_limit(monkeypatch):
    import json as jsonlib
    import requests

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_SCRIPT_MODEL", raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    sentence = "This silly robot serves coffee with a grin."
    scripts = [" ".join([sentence] * 20), " ".join([sentence] * 16)]
    calls = []

    class FakeResponse:
        status_code = 200
        text = ""

        def __init__(self, content):
            self.content = content

        def json(self):
            return {"choices": [{"message": {"content": self.content}}]}

    def fake_post(url, headers=None, json=None, timeout=None):
        content = jsonlib.dumps({"title": "Robot", "script": scripts[len(calls)]})
        calls.append(json)
        return FakeResponse(content)

    monkeypatch.setattr(requests, "post", fake_post)
    result = daily.generate_script("a robot barista", "cartoon", llm="auto")
    assert result["source"] == "nvidia"
    assert daily.word_count(result["script"]) == 128
    assert len(calls) == 2
    assert "too long" in calls[1]["messages"][1]["content"]


def test_daily_config_is_shorts_safe():
    cfg = yaml.safe_load((ROOT / "config" / "daily.yaml").read_text(encoding="utf-8"))
    assert cfg["style"]["name"] == "cartoon"
    assert 0 < float(cfg["project"]["max_duration"]) <= 60
    assert float(cfg["project"]["max_audio_speed"]) >= 1.0
    assert cfg["script"]["provider"] == "stub"


def test_cli_max_duration_override():
    args = build_parser().parse_args(["run", "script.txt", "--max-duration", "42.5"])
    cfg = Config({})
    _apply_overrides(cfg, args)
    assert cfg.get("project.max_duration") == 42.5


def test_daily_runtime_config_absolute_paths(tmp_path):
    base = yaml.safe_load((ROOT / "config" / "daily.yaml").read_text())
    cfg = daily.build_runtime_config(
        base,
        out_dir=tmp_path / "out",
        work_dir=tmp_path / "work",
        max_duration=59.5,
        image_provider="stub",
        tts_provider="espeak",
        image_model=None,
        tts_voice=None,
    )
    assert cfg["project"]["out_dir"] == str((tmp_path / "out").resolve())
    assert cfg["project"]["work_dir"] == str((tmp_path / "work").resolve())
    assert cfg["project"]["max_duration"] == 59.5
    assert cfg["script"]["provider"] == "stub"
    assert cfg["images"]["provider"] == "stub"
    assert cfg["tts"]["provider"] == "espeak"
    assert cfg["tts"]["voice"] == "en-us"


def test_daily_dry_run_subprocess(tmp_path):
    env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "NVIDIA_API_KEY", "ELEVENLABS_API_KEY", "REPLICATE_API_TOKEN"):
        env.pop(key, None)
    state_path = tmp_path / "topics.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.daily_short",
            "--llm",
            "offline",
            "--dry-run",
            "--date",
            "2026-12-16",
            "--topic",
            "a duck who becomes a lawyer and argues with bread",
            "--state-file",
            str(state_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--work-dir",
            str(tmp_path / "work"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert 120 <= payload["word_count"] <= 150
    assert payload["topic"] == "a duck who becomes a lawyer and argues with bread"
    assert payload["providers"]["script"] == "offline"
    assert not state_path.exists()


def test_pipeline_enforces_max_duration(tmp_path):
    try:
        ffmpeg_path()
    except FFmpegError:
        pytest.skip("ffmpeg not available")

    text = (
        "One very long sentence about a cat that refuses to move from the warm spot on the floor. "
        "Another long sentence explains why the dog is now completely confused by this behavior. "
        "A third sentence adds a ridiculous twist involving a vacuum cleaner and a missing sandwich. "
        "The final sentence promises a sequel that absolutely nobody asked for."
    )
    cfg = Config({}, tmp_path)
    cfg.data["project"].update(
        width=270,
        height=480,
        fps=12,
        workers=2,
        out_dir=str(tmp_path / "out"),
        work_dir=str(tmp_path / "work"),
        max_duration=14.0,
    )
    cfg.data["script"]["scenes"] = 4
    cfg.data["captions"]["enabled"] = False
    cfg.data["title"]["enabled"] = False

    project = Pipeline(cfg).run(text, name="duration-limit")
    duration = probe_duration(project.out_path)
    assert duration <= 14.0
    assert project.meta["pacing"]["audio_speed"] > 1.0
    assert project.meta["pacing"]["final_duration"] == pytest.approx(duration, abs=0.05)
    assert [scene.text for scene in project.scenes] == [
        "One very long sentence about a cat that refuses to move from the warm spot on the floor.",
        "Another long sentence explains why the dog is now completely confused by this behavior.",
        "A third sentence adds a ridiculous twist involving a vacuum cleaner and a missing sandwich.",
        "The final sentence promises a sequel that absolutely nobody asked for.",
    ]


def test_runtime_config_uses_llm_splitter_when_available(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    base = yaml.safe_load((ROOT / "config" / "daily.yaml").read_text())
    cfg = daily.build_runtime_config(
        base,
        out_dir=tmp_path / "out",
        work_dir=tmp_path / "work",
        max_duration=59.5,
        image_provider="stub",
        tts_provider="espeak",
        image_model=None,
        tts_voice=None,
        llm_mode="nvidia",
    )
    script = cfg["script"]
    assert script["provider"] == "openai"
    assert script["api_key_env"] == "NVIDIA_API_KEY"
    assert script["base_url"] == "https://integrate.api.nvidia.com/v1"
    assert script["model"] == "qwen/qwen4-35b-a3b"
    assert script["fallback"] == "stub"
    assert script["preserve_text"] is True
    assert script["chat_template_kwargs"] == {"enable_thinking": False}


def test_llm_splitter_falls_back_to_stub_on_error(monkeypatch):
    import requests

    from vgt.providers.llm import OpenAILLM

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")

    class FailResponse:
        status_code = 500
        text = "boom"

    monkeypatch.setattr(requests, "post", lambda *a, **k: FailResponse())
    llm = OpenAILLM(
        {
            "provider": "openai",
            "base_url": "https://integrate.api.nvidia.com/v1",
            "api_key_env": "NVIDIA_API_KEY",
            "model": "qwen/qwen4-35b-a3b",
            "fallback": "stub",
        }
    )
    result = llm.generate("One short beat. Two short beat.", scenes=2, max_chars=100)
    assert [s["text"] for s in result["scenes"]] == ["One short beat.", "Two short beat."]
    assert all("no text" in s["image_prompt"] for s in result["scenes"])


def test_llm_splitter_rejects_altered_narration(monkeypatch):
    import requests

    from vgt.providers.llm import OpenAILLM

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    content = json.dumps(
        {
            "title": "T",
            "scenes": [
                {"text": "A completely rewritten line.", "image_prompt": "a cat on a roof, no text"},
                {"text": "Second line.", "image_prompt": "a dog in a park, no text"},
            ],
        }
    )

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse())
    cfg = {
        "provider": "openai",
        "api_key_env": "OPENAI_API_KEY",
        "model": "gpt-4o-mini",
        "preserve_text": True,
        "fallback": "stub",
    }
    result = OpenAILLM(cfg).generate("Original first line. Original second line.", scenes=2)
    assert result["title"] == "Original first line"
    assert " ".join(s["text"] for s in result["scenes"]) == (
        "Original first line. Original second line."
    )
    assert all("no text" in s["image_prompt"] for s in result["scenes"])


def test_llm_splitter_keeps_good_visual_prompts(monkeypatch):
    import requests

    from vgt.providers.llm import OpenAILLM

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    content = json.dumps(
        {
            "title": "Pigeon Bakery",
            "scenes": [
                {
                    "text": "A pigeon runs a tiny bakery.",
                    "image_prompt": "a plump pigeon in a chef hat behind a tiny bakery counter, cartoon, no text",
                    "motion": "zoom_in",
                },
                {
                    "text": "The croissants catch fire.",
                    "image_prompt": "flames leaping from a tray of croissants while the pigeon gasps, cartoon, no text",
                    "motion": "pan_left",
                },
            ],
        }
    )

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse())
    cfg = {
        "provider": "openai",
        "api_key_env": "OPENAI_API_KEY",
        "model": "gpt-4o-mini",
        "preserve_text": True,
        "fallback": "stub",
    }
    result = OpenAILLM(cfg).generate("A pigeon runs a tiny bakery. The croissants catch fire.", scenes=2)
    assert result["title"] == "Pigeon Bakery"
    assert result["scenes"][0]["image_prompt"].startswith("a plump pigeon in a chef hat")
    assert result["scenes"][0]["motion"] == "zoom_in"
