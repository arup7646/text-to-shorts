"""Image providers: prompt + style preset -> a still."""
from __future__ import annotations

import base64
import hashlib
import os
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Optional
from urllib.parse import quote

from .. import png
from ..ffmpeg_tools import ffmpeg_path
from .base import ProviderError, register


def _requests():
    try:
        import requests  # type: ignore

        return requests
    except ImportError as exc:  # pragma: no cover
        raise ProviderError(
            "install the http extra: pip install 'text-to-shorts[http]'"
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
        full_prompt = prompt + preset.lora_tags()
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


def openai_image_size(model: str, width: int, height: int) -> str:
    """Pick a size accepted by the configured OpenAI image model."""
    model = str(model or "").lower()
    if model.startswith("dall-e-3"):
        return "1024x1792" if height >= width else "1792x1024"
    if model.startswith("dall-e-2"):
        return "1024x1024"
    # gpt-image-1 and compatible endpoints accept these three sizes only.
    if height > width * 1.1:
        return "1024x1536"
    if width > height * 1.1:
        return "1536x1024"
    return "1024x1024"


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
        size = openai_image_size(model, width, height)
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


def nvidia_image_size(width: int, height: int, max_pixels: int = 1_062_400) -> tuple[int, int]:
    """Fit the requested image into the NVIDIA NIM hosted pixel budget.

    Hosted FLUX endpoints cap total pixels (1,062,400 at the time of writing)
    and expect dimensions on a 16-pixel grid. Scale the aspect ratio down and
    floor to the grid so portrait prompts still come back tall.
    """
    width = max(16, int(width))
    height = max(16, int(height))
    if width * height > max_pixels:
        scale = (max_pixels / float(width * height)) ** 0.5
        width = max(256, int(width * scale) // 16 * 16)
        height = max(256, int(height * scale) // 16 * 16)
    return width, height


_POLLINATIONS_LOCK = threading.Lock()
_POLLINATIONS_NEXT = 0.0


def _trim_pollinations_branding(path: str, keep: float = 0.94) -> None:
    """Crop the wordmark the free Pollinations endpoint burns into images.

    The classic endpoint brands every response in the bottom-right corner. The
    renderer cover-crops the sides for 9:16 but keeps the full height, so trim
    the bottom strip here. A missing ffmpeg leaves the image untouched.
    """
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        return
    tmp = f"{path}.trim.jpg"
    try:
        subprocess.run(
            [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", path,
                "-vf", f"crop=iw:trunc(ih*{keep}/2)*2:0:0",
                "-q:v", "2", tmp,
            ],
            check=True,
            timeout=60,
        )
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass


def _pollinations_error(response) -> str:
    """Summarise a Pollinations error body for logs and exception text."""
    status = getattr(response, "status_code", "?")
    code = ""
    message = ""
    try:
        body = response.json()
    except Exception:
        body = None
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            code = str(err.get("code") or "")
            message = str(err.get("message") or "")
            details = err.get("details")
            if isinstance(details, dict):
                field_errors = details.get("fieldErrors") or {}
                if isinstance(field_errors, dict):
                    parts = [
                        f"{name}: {', '.join(str(v) for v in values)}"
                        for name, values in field_errors.items()
                        if values
                    ]
                    if parts:
                        message = f"{message} ({'; '.join(parts)})" if message else "; ".join(parts)
        elif err:
            message = str(err)
    if not message:
        message = (getattr(response, "text", "") or "").strip()[:200]
    parts = [f"HTTP {status}"]
    if code:
        parts.append(code)
    if message:
        parts.append(message)
    return " ".join(parts)


def _retry_after(response, default: float) -> float:
    headers = getattr(response, "headers", None) or {}
    raw = headers.get("retry-after")
    if raw is None:
        raw = headers.get("Retry-After")
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return default


class PollinationsImages(BaseImageProvider):
    """Pollinations images: keyed generation when available, else classic free.

    With a key in ``POLLINATIONS_API_KEY`` (or ``api_key_env``) requests go to
    gen.pollinations.ai with ``Authorization: Bearer``: no per-IP limit, no
    wordmark, choice of model (``POLLINATIONS_IMAGE_MODEL``, default ``flux``
    = FLUX.1 schnell).

    Without a key the free classic endpoint is used: it serves the ``sana``
    model, scales to a 768x768 pixel area, burns in a wordmark (trimmed here)
    and allows one image per 45 seconds per IP. Requests are serialised and
    spaced under a lock, and HTTP 402 FREE_LIMIT responses are retried after
    the server's Retry-After. Because the limit is per IP, shared IPs such as
    CI runners are unreliable without a key.
    """

    name = "pollinations"

    def _api_key(self) -> str:
        env = self.cfg.get("api_key_env") or "POLLINATIONS_API_KEY"
        return os.environ.get(env, "").strip()

    @staticmethod
    def _seed(prompt: str, preset) -> int:
        # Pollinations validates 0 <= seed <= 2147483647 (the 31-bit range).
        seed = getattr(preset, "seed", None)
        if seed is not None and int(seed) >= 0:
            return min(int(seed), 2_147_483_647)
        return int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16) & 0x7FFFFFFF

    @staticmethod
    def _write_image(response, out_path: str) -> None:
        content_type = (response.headers.get("content-type") or "").lower()
        content = response.content
        if not content_type.startswith("image/") or len(content) < 1024:
            raise ProviderError(
                f"pollinations returned non-image data ({content_type or 'unknown'})",
                retryable=False,
            )
        with open(out_path, "wb") as fh:
            fh.write(content)

    def generate(self, prompt: str, preset, out_path: str) -> str:
        requests = _requests()
        width, height = self._size(preset)
        seed = self._seed(prompt, preset)
        api_key = self._api_key()
        if api_key:
            return self._generate_keyed(
                requests, api_key, prompt, width, height, seed, out_path
            )
        return self._generate_classic(requests, prompt, width, height, seed, out_path)

    def _generate_keyed(
        self,
        requests,
        api_key: str,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        out_path: str,
    ) -> str:
        base = (
            self.cfg.get("keyed_base_url") or "https://gen.pollinations.ai/image"
        ).rstrip("/")
        url = f"{base}/{quote(prompt, safe='')}"
        model = (
            os.environ.get("POLLINATIONS_IMAGE_MODEL")
            or self.cfg.get("keyed_model")
            or self.cfg.get("model")
            or "flux"
        ).strip()
        params = {"width": width, "height": height, "seed": seed, "model": model}
        headers = {
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "text-to-shorts/0.2",
            "Accept": "image/*",
        }
        timeout = float(self.cfg.get("timeout", 240))
        attempts = max(1, int(self.cfg.get("attempts", 3)))
        last_error = ""
        for attempt in range(attempts):
            response = requests.get(url, params=params, headers=headers, timeout=timeout)
            if response.status_code == 200:
                self._write_image(response, out_path)
                return out_path
            last_error = _pollinations_error(response)
            if response.status_code == 401:
                raise ProviderError(
                    f"pollinations API key rejected ({last_error}); check POLLINATIONS_API_KEY",
                    retryable=False,
                )
            if response.status_code in (429, 502, 503) and attempt < attempts - 1:
                time.sleep(min(_retry_after(response, 10.0), 60.0))
                continue
            break
        retryable = response.status_code in (429, 502, 503)
        raise ProviderError(f"pollinations {last_error}", retryable=retryable)

    def _generate_classic(
        self,
        requests,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        out_path: str,
    ) -> str:
        base = (
            self.cfg.get("base_url") or "https://image.pollinations.ai/prompt"
        ).rstrip("/")
        url = f"{base}/{quote(prompt, safe='')}"
        params = {"width": width, "height": height, "seed": seed}
        timeout = float(self.cfg.get("timeout", 240))
        min_interval = float(self.cfg.get("min_interval", 45.0))
        attempts = max(1, int(self.cfg.get("attempts", 4)))
        last_error = ""
        for attempt in range(attempts):
            global _POLLINATIONS_NEXT
            with _POLLINATIONS_LOCK:
                wait = _POLLINATIONS_NEXT - time.time()
                if wait > 0:
                    time.sleep(wait)
                response = requests.get(url, params=params, timeout=timeout)
                _POLLINATIONS_NEXT = time.time() + min_interval
            if response.status_code == 200:
                self._write_image(response, out_path)
                _trim_pollinations_branding(out_path)
                return out_path
            last_error = _pollinations_error(response)
            if response.status_code in (402, 429, 503) and attempt < attempts - 1:
                default = 45.0 if response.status_code == 402 else 10.0
                delay = _retry_after(response, default)
                with _POLLINATIONS_LOCK:
                    _POLLINATIONS_NEXT = max(_POLLINATIONS_NEXT, time.time() + delay)
                continue
            break
        retryable = response.status_code >= 500
        raise ProviderError(
            f"pollinations {last_error or 'did not return an image'}",
            retryable=retryable,
        )


class NvidiaImages(BaseImageProvider):
    """NVIDIA NIM hosted image generation (FLUX Klein endpoints).

    Request schema is the NIM visual-genai one: POST /v1/genai/<model> with
    prompt/width/height/steps/cfg_scale and a JPEG returned base64-encoded in
    artifacts[0].base64. Sizes are fitted to the hosted pixel cap, and the
    per-model step/CFG bounds are clamped to what the endpoint accepts.

    Hosted NIM applies a content guardrail that can reject perfectly ordinary
    prompts (finishReason CONTENT_FILTERED). When ``fallback`` is set to
    ``pollinations``, rejected requests fall back to the free Pollinations
    endpoint, and later scenes skip NIM for the rest of the run.
    """

    name = "nvidia"
    max_pixels = 1_062_400

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg)
        fallback = str(cfg.get("fallback") or "").strip().lower()
        self._fallback = None
        if fallback in ("pollinations", "auto"):
            fallback_cfg = dict(cfg)
            fallback_cfg["base_url"] = (
                cfg.get("fallback_base_url") or "https://image.pollinations.ai/prompt"
            )
            fallback_cfg["keyed_base_url"] = (
                cfg.get("fallback_keyed_base_url") or "https://gen.pollinations.ai/image"
            )
            fallback_cfg["model"] = cfg.get("fallback_model") or "flux"
            fallback_cfg["api_key_env"] = "POLLINATIONS_API_KEY"
            self._fallback = PollinationsImages(fallback_cfg)
        self._nvidia_disabled = False

    def generate(self, prompt: str, preset, out_path: str) -> str:
        if self._nvidia_disabled and self._fallback is not None:
            return self._fallback.generate(prompt, preset, out_path)
        try:
            return self._generate_nvidia(prompt, preset, out_path)
        except ProviderError as exc:
            if self._fallback is None:
                raise
            print(
                f"[images] nvidia unavailable ({exc}); falling back to pollinations",
                file=sys.stderr,
            )
            self._nvidia_disabled = True
            return self._fallback.generate(prompt, preset, out_path)

    def _generate_nvidia(self, prompt: str, preset, out_path: str) -> str:
        requests = _requests()
        key_env = self.cfg.get("api_key_env") or "NVIDIA_API_KEY"
        api_key = os.environ.get(key_env, "").strip()
        if not api_key:
            raise ProviderError(f"missing API key: set {key_env}")
        base = (
            self.cfg.get("base_url") or "https://ai.api.nvidia.com/v1/genai"
        ).rstrip("/")
        model = (self.cfg.get("model") or "black-forest-labs/flux.2-klein-4b").strip()
        width, height = self._size(preset)
        width, height = nvidia_image_size(width, height, self.max_pixels)

        steps = int(self.cfg.get("steps") or preset.steps or 4)
        cfg_scale = float(
            self.cfg.get("cfg_scale")
            if self.cfg.get("cfg_scale") is not None
            else preset.cfg_scale
        )
        model_lower = model.lower()
        if "flux.2-klein" in model_lower:
            steps = min(steps, 4)
            cfg_scale = min(cfg_scale, 1.0)
        elif "flux-3-image-klein" in model_lower:
            cfg_scale = max(cfg_scale, 1.01)

        payload = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "steps": max(1, steps),
            "cfg_scale": cfg_scale,
        }
        response = requests.post(
            f"{base}/{model.lstrip('/')}",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=float(self.cfg.get("timeout", 180)),
        )
        if response.status_code >= 400:
            raise ProviderError(f"nvidia HTTP {response.status_code}: {response.text[:300]}")
        body = response.json()
        artifacts = body.get("artifacts") or []
        if not artifacts:
            raise ProviderError(f"nvidia returned no image: {str(body)[:300]}")
        artifact = artifacts[0] or {}
        finish = artifact.get("finishReason")
        if finish and str(finish).upper() != "SUCCESS":
            raise ProviderError(
                f"nvidia image generation failed: {finish}",
                retryable=str(finish).upper() != "CONTENT_FILTERED",
            )
        encoded = artifact.get("base64")
        if not encoded:
            raise ProviderError("nvidia response contained no image data")
        with open(out_path, "wb") as fh:
            fh.write(base64.b64decode(encoded))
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
register("images", "nvidia", NvidiaImages)
register("images", "pollinations", PollinationsImages)
register("images", "replicate", ReplicateImages)
