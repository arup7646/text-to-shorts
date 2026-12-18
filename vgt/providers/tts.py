"""TTS providers: narration text -> a wav file, plus its duration."""
from __future__ import annotations

import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import wave
from typing import Any, Dict

from ..ffmpeg_tools import FFmpegError, ffmpeg_path, probe_duration, run
from .base import ProviderError, register

WORD_RE = re.compile(r"[A-Za-z0-9']+")


def _write_wav(path: str, samples, sample_rate: int) -> None:
    with wave.open(path, "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        frames = bytearray()
        for value in samples:
            v = max(-1.0, min(1.0, value))
            frames.extend(int(v * 32000).to_bytes(2, "little", signed=True))
        fh.writeframes(bytes(frames))


class BaseTTS:
    name = "base"

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

    def synthesize(self, text: str, out_path: str) -> float:
        raise NotImplementedError


class StubTTS(BaseTTS):
    """Formant-ish babble so the pipeline has real timing without a service."""

    name = "stub"

    def synthesize(self, text: str, out_path: str) -> float:
        sample_rate = 22050
        words = WORD_RE.findall(text or "")
        duration = max(0.9, len(words) / 2.55 + 0.45)
        total = int(duration * sample_rate)
        samples = [0.0] * total
        rng = random.Random(abs(hash(text)) & 0xFFFFFFFF)
        pos = 0
        while pos < total:
            syllable = rng.randint(int(0.07 * sample_rate), int(0.20 * sample_rate))
            f0 = rng.uniform(95.0, 190.0)
            amp = rng.uniform(0.18, 0.42)
            for i in range(syllable):
                idx = pos + i
                if idx >= total:
                    break
                env = math.sin(math.pi * (i / syllable)) ** 0.7
                t = idx / sample_rate
                tone = (
                    0.60 * math.sin(2 * math.pi * f0 * t)
                    + 0.25 * math.sin(2 * math.pi * f0 * 2.0 * t)
                    + 0.10 * math.sin(2 * math.pi * f0 * 3.0 * t)
                )
                samples[idx] += amp * env * tone
            pos += syllable + rng.randint(int(0.008 * sample_rate), int(0.045 * sample_rate))
        # soft limiter + short fade so clips never click
        peak = max(1e-6, max(abs(s) for s in samples))
        gain = 0.9 / peak if peak > 0.9 else 1.0
        fade = min(len(samples) // 8, int(0.02 * sample_rate))
        for i in range(len(samples)):
            value = samples[i] * gain
            if i < fade:
                value *= i / fade
            elif i > len(samples) - fade:
                value *= (len(samples) - i) / fade
            samples[i] = value
        _write_wav(out_path, samples, sample_rate)
        return len(samples) / sample_rate


class ElevenLabsTTS(BaseTTS):
    name = "elevenlabs"

    def synthesize(self, text: str, out_path: str) -> float:
        try:
            import requests
        except ImportError as exc:  # pragma: no cover
            raise ProviderError(
                "install the http extra: pip install 'text-to-shorts[http]'"
            ) from exc
        api_key = os.environ.get(self.cfg.get("api_key_env") or "ELEVENLABS_API_KEY", "")
        if not api_key:
            raise ProviderError(
                f"missing API key: set {self.cfg.get('api_key_env') or 'ELEVENLABS_API_KEY'}"
            )
        voice = str(self.cfg.get("voice") or "")
        if not voice or voice == "default":
            voice = "21m00Tcm4TlvDq8ikWAM"
        model = self.cfg.get("model") or "eleven_multilingual_v2"
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice}"
        response = requests.post(
            url,
            headers={"xi-api-key": api_key, "Content-Type": "application/json"},
            json={
                "text": text,
                "model_id": model,
                "voice_settings": {
                    "stability": float(self.cfg.get("stability", 0.5)),
                    "similarity_boost": float(self.cfg.get("similarity_boost", 0.75)),
                },
            },
            timeout=float(self.cfg.get("timeout", 120)),
        )
        if response.status_code >= 400:
            raise ProviderError(
                f"elevenlabs HTTP {response.status_code}: {response.text[:300]}"
            )
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp.write(response.content)
            mp3_path = tmp.name
        try:
            run([
                ffmpeg_path(), "-y", "-i", mp3_path,
                "-ar", "22050", "-ac", "1", out_path,
            ])
        finally:
            try:
                os.unlink(mp3_path)
            except OSError:
                pass
        return probe_duration(out_path)


class PiperTTS(BaseTTS):
    name = "piper"

    def synthesize(self, text: str, out_path: str) -> float:
        binary = self.cfg.get("binary") or shutil.which("piper")
        model = self.cfg.get("piper_model") or self.cfg.get("model")
        if not binary:
            raise ProviderError("piper binary not found on PATH (or set tts.binary)")
        if not model:
            raise ProviderError("set tts.piper_model to a .onnx voice file")
        proc = subprocess.run(
            [binary, "--model", model, "--output_file", out_path],
            input=text,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if proc.returncode != 0 or not os.path.exists(out_path):
            raise ProviderError(f"piper failed: {proc.stderr[-300:]}")
        return probe_duration(out_path)


class EspeakTTS(BaseTTS):
    name = "espeak"

    def synthesize(self, text: str, out_path: str) -> float:
        binary = self.cfg.get("binary")
        for candidate in (binary, "espeak-ng", "espeak"):
            if candidate and shutil.which(candidate):
                binary = candidate
                break
        else:
            raise ProviderError("espeak-ng/espeak not found on PATH")
        speed = int(float(self.cfg.get("speed", 1.0)) * 165)
        voice = self.cfg.get("voice") or "en-us"
        if voice == "default":
            voice = "en-us"
        proc = subprocess.run(
            [binary, "-w", out_path, "-s", str(speed), "-v", voice, text],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode != 0 or not os.path.exists(out_path):
            raise ProviderError(f"espeak failed: {proc.stderr[-300:]}")
        try:
            return probe_duration(out_path)
        except FFmpegError:
            return 0.0


register("tts", "stub", StubTTS)
register("tts", "elevenlabs", ElevenLabsTTS)
register("tts", "piper", PiperTTS)
register("tts", "espeak", EspeakTTS)
