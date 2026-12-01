"""Image providers: prompt + style preset -> a still."""
from __future__ import annotations

import base64
import os
import time
from typing import Any, Dict, Optional

from .. import png
from .base import ProviderError, register


def _requests():
    try:
        import requests  # type: ignore

        return requests
    except ImportError as exc:  # pragma: no cover
        raise ProviderError(
            "install the http extra: pip install 'videogpt-open[http]'"
        ) from exc


class BaseImageProvider:
    name = "base"

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

    def generate(self, prompt: str, preset, out_path: str) -> str:
        raise NotImplementedError

    def _size(self, preset) -> tuple[int, int]:
        return int(preset.width), int(preset.height)


class StubImages(BaseImageProvider):
    """Procedural placeholder art, no network, no dependencies."""

    name = "stub"

    def generate(self, prompt: str, preset, out_path: str) -> str:
        width, height = self._size(preset)
        # Placeholder art is cheap; cap it so a 4K request stays fast.
        scale = min(1.0, 900 / max(width, height))
        width, height = int(width * scale), int(height * scale)
        canvas = png.render_stub_image(prompt, width, height, seed=preset.seed)
        canvas.save(out_path)
        return out_path


class SDWebUIImages(BaseImageProvider):
    """Automatic1111 / Forge / SD.Next txt2img API."""

    name = "sdwebui"

    def generate(self, prompt: str, preset, out_path: str) -> str:
        requests = _requests()
        width, height = self._size(preset)
        full_prompt = prompt
        if preset.lora:
            full_prompt += f" <lora:{preset.lora}:{preset.lora_weight}>"
        payload = {
            "prompt": full_prompt,
            "negative_prompt": preset.negative_prompt,
            "steps": int(preset.steps),
            "cfg_scale": float(preset.cfg_scale),
            "width": width,
            "height": height,
            "seed": int(preset.seed) if preset.seed is not None else -1,
            "sampler_name": preset.extra.get("sampler", "DPM++ 2M Karras"),
            "batch_size": 1,
        }
        if preset.model:
            payload["override_settings"] = {"sd_model_checkpoint": preset.model}
            payload["override_settings_restore_afterwards"] = False
        base = (self.cfg.get("base_url") or "http://127.0.0.1:7860").rstrip("/")
        response = requests.post(
            f"{base}/sdapi/v1/txt2img",
            json=payload,
            timeout=float(self.cfg.get("timeout", 180)),
        )
        if response.status_code >= 400:
            raise ProviderError(f"sdwebui HTTP {response.status_code}: {response.text[:300]}")
        images = response.json().get("images") or []
        if not images:
            raise ProviderError("sdwebui returned no images")
        with open(out_path, "wb") as fh:
            fh.write(base64.b64decode(images[0].split(",", 1)[-1]))
        return out_path


class OpenAIImages(BaseImageProvider):
    """OpenAI images API (gpt-image-1 / dall-e-3)."""

    name = "openai"

    def generate(self, prompt: str, preset, out_path: str) -> str:
        requests = _requests()
        api_key = os.environ.get(self.cfg.get("api_key_env") or "OPENAI_API_KEY", "")
        if not api_key:
            raise ProviderError(
                f"missing API key: set {self.cfg.get('api_key_env') or 'OPENAI_API_KEY'}"
            )
        base = (self.cfg.get("base_url") or "https://api.openai.com/v1").rstrip("/")
        model = self.cfg.get("model") or "gpt-image-1"
        width, height = self._size(preset)
        size = f"{width}x{height}"
        if model == "dall-e-3":
            size = "1024x1792" if height >= width else "1792x1024"
        body = {"model": model, "prompt": prompt, "n": 1, "size": size}
        if model == "dall-e-3":
            body["response_format"] = "b64_json"
        response = requests.post(
            f"{base}/images/generations",
            headers={"Authorization": f"Bearer {api_key}"},
            json=body,
            timeout=float(self.cfg.get("timeout", 180)),
        )
        if response.status_code >= 400:
            raise ProviderError(f"images HTTP {response.status_code}: {response.text[:300]}")
        item = (response.json().get("data") or [{}])[0]
        if item.get("b64_json"):
            with open(out_path, "wb") as fh:
                fh.write(base64.b64decode(item["b64_json"]))
        elif item.get("url"):
            media = requests.get(item["url"], timeout=float(self.cfg.get("timeout", 180)))
            media.raise_for_status()
            with open(out_path, "wb") as fh:
                fh.write(media.content)
        else:
            raise ProviderError("images response contained no data")
        return out_path


class ReplicateImages(BaseImageProvider):
    """Replicate predictions API (any version that accepts prompt/width/height)."""

    name = "replicate"

    def generate(self, prompt: str, preset, out_path: str) -> str:
        requests = _requests()
        token = os.environ.get(self.cfg.get("api_key_env") or "REPLICATE_API_TOKEN", "")
        if not token:
            raise ProviderError(
                f"missing API key: set {self.cfg.get('api_key_env') or 'REPLICATE_API_TOKEN'}"
            )
        version = self.cfg.get("version") or preset.extra.get("replicate_version")
        if not version:
            raise ProviderError("images.version (a Replicate model version hash) is required")
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        body = {
            "version": version,
            "input": {
                "prompt": prompt,
                "negative_prompt": preset.negative_prompt,
                "width": int(preset.width),
                "height": int(preset.height),
                "num_inference_steps": int(preset.steps),
                "guidance_scale": float(preset.cfg_scale),
                "seed": preset.seed,
            },
        }
        response = requests.post(
            "https://api.replicate.com/v1/predictions", headers=headers, json=body, timeout=60
        )
        if response.status_code >= 400:
            raise ProviderError(f"replicate HTTP {response.status_code}: {response.text[:300]}")
        prediction = response.json()
        deadline = time.time() + float(self.cfg.get("timeout", 300))
        while prediction.get("status") in ("starting", "processing"):
            if time.time() > deadline:
                raise ProviderError("replicate prediction timed out")
            time.sleep(2)
            poll = requests.get(prediction["urls"]["get"], headers=headers, timeout=60)
            prediction = poll.json()
        if prediction.get("status") != "succeeded":
            raise ProviderError(f"replicate failed: {prediction.get('error')}")
        output = prediction.get("output")
        url = output[0] if isinstance(output, list) else output
        media = requests.get(url, timeout=120)
        media.raise_for_status()
        with open(out_path, "wb") as fh:
            fh.write(media.content)
        return out_path


register("images", "stub", StubImages)
register("images", "sdwebui", SDWebUIImages)
register("images", "openai", OpenAIImages)
register("images", "replicate", ReplicateImages)
