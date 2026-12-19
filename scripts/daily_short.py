"""Generate one daily ~60-second cartoon short and record its topic.

This is the automation layer around `vgt`:

1. pick a topic that is not in the recent state history,
2. write a 120-150 word narration (OpenAI-compatible LLM or offline template),
3. render it through `vgt run` with the cartoon style and a hard duration budget,
4. write `out/<slug>.json` / `out/latest.json` metadata for a future uploader,
5. append the successful topic to `.github/state/topics.json`.

Works offline with the bundled stub providers (and the local `espeak-ng` voice
when available). Set `OPENAI_API_KEY` or `NVIDIA_API_KEY` to upgrade script and
image quality without changing this script; `ELEVENLABS_API_KEY` upgrades voice.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import shutil
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

try:
    from .topics import TOPIC_BANK
except ImportError:  # pragma: no cover - direct `python scripts/daily_short.py`
    from topics import TOPIC_BANK

from vgt.ffmpeg_tools import probe_duration
from vgt.models import slugify

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE = REPO_ROOT / ".github" / "state" / "topics.json"
DEFAULT_CONFIG = REPO_ROOT / "config" / "daily.yaml"

MIN_SCRIPT_WORDS = 120
MAX_SCRIPT_WORDS = 150
TARGET_SCRIPT_WORDS = "130-145"
BASE_TAGS = ["shorts", "cartoon", "animation", "funny", "comedy"]

WORD_RE = re.compile(r"[A-Za-z0-9']+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this",
    "these", "those", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "we",
    "you", "they", "he", "she", "i", "my", "our", "your", "their", "his", "her",
    "not", "no", "so", "very", "just", "can", "will", "would", "could", "should",
    "have", "has", "had", "do", "does", "did", "about", "into", "over", "under",
    "there", "here", "when", "while", "how", "why", "what", "who", "which",
}

OFFLINE_TEMPLATES = [
    (
        "Picture this: {topic}. Sounds like a normal day, right? Wrong. "
        "At first, everything goes exactly to plan, which is the first red flag. "
        "Then one tiny mistake snowballs into a very big problem, and suddenly "
        "everyone is running in circles. Nobody knows what to do. Everybody has "
        "an opinion. And the loudest opinion is definitely the worst one. Just "
        "when it looks like total disaster, the weirdest, smallest idea saves the "
        "entire day. Nobody can believe it actually worked, especially the one who "
        "caused the whole mess. The next morning, the exact same chaos starts all "
        "over again. Some lessons just never stick. Somehow, this is not even the "
        "weirdest part. Nobody is prepared for what happens next. By dinner, the "
        "whole town is arguing about whose fault it was."
    ),
    (
        "Okay, so here is the situation: {topic}. In theory, this should be easy. "
        "In practice, it is a complete catastrophe. First, someone has a brilliant "
        "idea. Second, that idea immediately makes everything worse. Third, a small "
        "animal, a loud noise, or both arrive to finish the job. Everybody starts "
        "blaming everybody else, which solves absolutely nothing. Then, out of "
        "nowhere, the most ridiculous plan of all actually works. Nobody is more "
        "surprised than the person who suggested it as a joke. They celebrate for "
        "exactly five seconds before the next disaster begins. And that, somehow, "
        "is the least weird part of the day. Everyone will pretend this was the "
        "plan all along. The neighbors have already started taking bets. By sunset, "
        "someone has already made a documentary about it."
    ),
    (
        "Meet the star of today's cartoon: {topic}. This should have been a quiet, "
        "peaceful day. It was not. One bad decision leads to another, and another, "
        "until the whole neighborhood is involved. There is running, yelling, a "
        "suspicious amount of confetti, and at least one very confused bystander. "
        "Everyone tries to fix the problem in the most complicated way possible. "
        "It does not work. Then the simplest, silliest solution appears, and "
        "somehow it saves the day. The hero takes full credit, even though they "
        "caused most of the damage. Tomorrow, they will absolutely do it all again. "
        "The neighborhood will never be the same again. Nobody involved will ever "
        "explain it the same way twice. By the end, the neighbors are placing bets "
        "on tomorrow's sequel."
    ),
]

OFFLINE_EXTRA_BEATS = [
    "And somehow, everyone acts surprised.",
    "Nobody learns anything.",
    "The end. Probably.",
]


class DailyShortError(RuntimeError):
    pass


# --------------------------------------------------------------------------- text
def word_count(text: str) -> int:
    return len(WORD_RE.findall(text or ""))


def split_sentences(text: str) -> List[str]:
    return [part.strip() for part in SENTENCE_RE.split(text or "") if part.strip()]


def normalize_script(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    text = text.strip().strip('"').strip()
    text = re.sub(r"^(narration|script)\s*:\s*", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def trim_to_max_words(text: str, maximum: int = MAX_SCRIPT_WORDS) -> str:
    """Drop whole trailing sentences; never truncate inside a sentence."""
    if word_count(text) <= maximum:
        return text
    sentences = split_sentences(text)
    kept: List[str] = []
    used = 0
    for sentence in sentences:
        count = word_count(sentence)
        if used + count > maximum:
            break
        kept.append(sentence)
        used += count
    last = sentences[-1] if sentences else ""
    if last and (not kept or kept[-1] != last):
        count = word_count(last)
        if used + count <= maximum:
            kept.append(last)
    return " ".join(kept).strip()


def coerce_script_length(text: str) -> Optional[str]:
    """Return a complete-sentence script in range, or None if it cannot fit."""
    text = normalize_script(text)
    if not text:
        return None
    if word_count(text) > MAX_SCRIPT_WORDS:
        text = trim_to_max_words(text)
    count = word_count(text)
    if count < MIN_SCRIPT_WORDS or count > MAX_SCRIPT_WORDS:
        return None
    if not re.search(r"[.!?][\"']?$", text):
        text = text.rstrip() + "."
    return text


def offline_script(topic: str) -> str:
    variant = sum(ord(ch) for ch in topic) % len(OFFLINE_TEMPLATES)
    text = normalize_script(OFFLINE_TEMPLATES[variant].format(topic=topic))
    index = 0
    while word_count(text) < MIN_SCRIPT_WORDS:
        extra = OFFLINE_EXTRA_BEATS[index % len(OFFLINE_EXTRA_BEATS)]
        if extra not in text:
            text = text.rstrip() + " " + extra
        index += 1
        if index > len(OFFLINE_EXTRA_BEATS) * 2:
            break
    text = trim_to_max_words(text, MAX_SCRIPT_WORDS)
    return coerce_script_length(text) or text


def default_title(topic: str, limit: int = 90) -> str:
    title = topic.strip().rstrip(".")
    if title:
        title = title[0].upper() + title[1:]
    if len(title) > limit:
        title = title[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return title or "Daily Cartoon Short"


def default_description(title: str) -> str:
    return (
        f"{title}. A quick 60-second 2D cartoon short.\n\n"
        "#shorts #cartoon #animation #funny"
    )


def _clean_title(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip().strip('"')
    return text[:100].rstrip(" ,;:-")


def _clean_tags(value: Any, style: str) -> List[str]:
    tags: List[str] = []
    if isinstance(value, list):
        for item in value:
            tag = re.sub(r"[^A-Za-z0-9 _-]+", "", str(item or "")).strip()
            if tag and tag.lower() not in {t.lower() for t in tags}:
                tags.append(tag[:40])
    for tag in BASE_TAGS + ([style] if style else []):
        if tag.lower() not in {t.lower() for t in tags}:
            tags.append(tag)
    return tags[:12]


# ------------------------------------------------------------------------ OpenAI
def _parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            value = json.loads(raw[start:end + 1])
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _script_model(explicit: Optional[str], provider: str = "openai") -> str:
    if explicit:
        return explicit
    if provider == "nvidia":
        return os.environ.get("NVIDIA_SCRIPT_MODEL") or "qwen/qwen4-35b-a3b"
    return (
        os.environ.get("OPENAI_SCRIPT_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or "gpt-4o-mini"
    )


def _script_endpoint(provider: str) -> Tuple[str, str]:
    """Return (api_key_env, base_url) for a script provider."""
    if provider == "nvidia":
        return (
            "NVIDIA_API_KEY",
            os.environ.get("NVIDIA_SCRIPT_BASE_URL")
            or "https://integrate.api.nvidia.com/v1",
        )
    return (
        "OPENAI_API_KEY",
        os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
    )


def _openai_script(
    topic: str,
    style: str,
    model: str,
    feedback: str = "",
    provider: str = "openai",
) -> Dict[str, Any]:
    key_env, base = _script_endpoint(provider)
    api_key = os.environ.get(key_env, "").strip()
    if not api_key:
        raise DailyShortError(f"{key_env} is required for --llm {provider}")
    try:
        import requests
    except ImportError as exc:  # pragma: no cover - http extra is installed in CI
        raise DailyShortError("install the http extra: pip install 'text-to-shorts[http]'") from exc

    base = base.rstrip("/")
    system = (
        "You are a professional comedy writer for vertical 60-second 2D cartoon "
        "Shorts. You write tight, family-friendly visual comedy with a strong hook, "
        "escalating physical beats, and a clean button at the end. Return only the "
        "requested JSON object, with no markdown."
    )
    user = (
        f"TOPIC PREMISE: {topic}\n"
        f"VISUAL STYLE: {style} (2D cartoon, bold clean outlines, flat vibrant colors)\n"
        f"TARGET LENGTH: {TARGET_SCRIPT_WORDS} spoken words. Hard range: "
        f"{MIN_SCRIPT_WORDS}-{MAX_SCRIPT_WORDS} words.\n"
        "STRUCTURE: hook in the very first sentence, then three punchy escalating "
        "comedic moments, then a clear comedic ending. Write natural spoken "
        "narration only; never write labels such as 'Beat one' or 'Beat two'.\n"
        "RULES: spoken narration only. No scene numbers, camera directions, emojis, "
        "hashtags, markdown, or wrapping quotation marks. Keep every sentence "
        "complete, correctly spelled, with normal spacing, and easy to say out loud.\n"
        'Return strict JSON: {"title": "...", "script": "...", '
        '"description": "...", "tags": ["..."]}'
    )
    if feedback:
        user += f"\nREVISION NOTE: {feedback}"

    payload: Dict[str, Any] = {
        "model": model,
        "temperature": 0.8,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if provider == "nvidia":
        payload["max_tokens"] = int(os.environ.get("NVIDIA_SCRIPT_MAX_TOKENS", "1500"))
        # Qwen models on NIM support disabling thinking; otherwise reasoning
        # can consume the whole token budget and return null content.
        if "qwen" in model.lower():
            payload["chat_template_kwargs"] = {"enable_thinking": False}

    attempts: List[Dict[str, Any]] = [payload]
    if "response_format" in payload:
        without_format = dict(payload)
        without_format.pop("response_format", None)
        attempts.append(without_format)
    if "chat_template_kwargs" in payload:
        plain = dict(payload)
        plain.pop("response_format", None)
        plain.pop("chat_template_kwargs", None)
        attempts.append(plain)

    response = None
    for body_payload in attempts:
        response = requests.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=body_payload,
            timeout=float(os.environ.get("OPENAI_TIMEOUT", "90")),
        )
        if response.status_code < 400:
            break
    if response is None or response.status_code >= 400:
        status = response.status_code if response is not None else "no response"
        detail = response.text[:300] if response is not None else ""
        raise DailyShortError(f"{provider} script LLM HTTP {status}: {detail}")
    body = response.json()
    choices = body.get("choices") or []
    message = (choices[0].get("message") if choices else {}) or {}
    content = message.get("content")
    if content is None:
        raise DailyShortError(f"{provider} script LLM returned no content")
    data = _parse_json_object(content)
    if data is None:
        data = {"script": content}
    return data


def generate_script(
    topic: str,
    style: str,
    *,
    llm: str = "auto",
    model: Optional[str] = None,
    log=lambda message: None,
) -> Dict[str, Any]:
    mode = resolve_llm_mode(llm)
    key_env = "NVIDIA_API_KEY" if mode == "nvidia" else "OPENAI_API_KEY"
    if mode != "offline" and not os.environ.get(key_env):
        raise DailyShortError(f"{key_env} is required for --llm {mode}")
    if mode != "offline":
        chosen_model = _script_model(model, mode)
        feedback = ""
        last_count = 0
        for attempt in range(2):
            try:
                data = _openai_script(topic, style, chosen_model, feedback, provider=mode)
            except Exception as exc:
                log(f"script LLM failed ({exc}); using offline template")
                break
            raw_script = str(data.get("script") or data.get("narration") or "")
            raw_count = word_count(raw_script)
            if raw_count > MAX_SCRIPT_WORDS and attempt == 0:
                log(
                    f"script LLM returned {raw_count} words (need "
                    f"{MIN_SCRIPT_WORDS}-{MAX_SCRIPT_WORDS}); retrying"
                )
                feedback = (
                    f"The previous script was {raw_count} words, which is too long. "
                    f"Rewrite it to {TARGET_SCRIPT_WORDS} words, keeping the same "
                    "hook and ending with a complete comedic sentence."
                )
                continue
            script = coerce_script_length(raw_script)
            if script:
                title = _clean_title(data.get("title")) or default_title(topic)
                description = str(data.get("description") or "").strip()
                if not description:
                    description = default_description(title)
                return {
                    "script": script,
                    "title": title,
                    "description": description,
                    "tags": _clean_tags(data.get("tags"), style),
                    "source": mode,
                }
            last_count = raw_count
            feedback = (
                f"The previous script was {last_count} words. Rewrite it to "
                f"{TARGET_SCRIPT_WORDS} words, ending with a complete sentence."
            )
            log(
                f"script LLM returned {last_count} words (need "
                f"{MIN_SCRIPT_WORDS}-{MAX_SCRIPT_WORDS}); retrying"
            )
        log("script LLM did not produce a usable length; using offline template")

    script = offline_script(topic)
    title = default_title(topic)
    return {
        "script": script,
        "title": title,
        "description": default_description(title),
        "tags": _clean_tags([], style),
        "source": "offline",
    }


# ------------------------------------------------------------------------ topic state
def load_state(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"version": 1, "topics": []}
    try:
        raw = json.loads(path.read_text(encoding="utf-8") or "{}")
    except json.JSONDecodeError as exc:
        raise DailyShortError(f"state file is not valid JSON: {path}: {exc}") from exc
    if isinstance(raw, list):
        raw = {"version": 1, "topics": raw}
    if not isinstance(raw, dict):
        raise DailyShortError(f"state file must contain an object or list: {path}")
    topics = raw.get("topics") or []
    if not isinstance(topics, list):
        raise DailyShortError(f"state file 'topics' must be a list: {path}")
    raw["topics"] = [record for record in topics if isinstance(record, dict)]
    raw.setdefault("version", 1)
    return raw


def save_state(path: Path, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload = json.dumps(state, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(payload, encoding="utf-8")
    os.replace(temp, path)


def _normalize_topic(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").casefold()).strip()


def _topic_tokens(text: str) -> set:
    return {
        word
        for word in _normalize_topic(text).split()
        if len(word) > 2 and word not in STOPWORDS
    }


def _record_date(record: Dict[str, Any]) -> Optional[date]:
    raw = str(record.get("date") or "")[:10]
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return None


def is_recent_duplicate(
    topic: str,
    state: Dict[str, Any],
    today: date,
    repeat_after_days: int = 180,
) -> bool:
    cutoff = today - timedelta(days=max(0, repeat_after_days))
    norm = _normalize_topic(topic)
    tokens = _topic_tokens(topic)
    for record in state.get("topics") or []:
        used = _record_date(record)
        if used is not None and used < cutoff:
            continue
        other = _normalize_topic(str(record.get("topic") or ""))
        if not other:
            continue
        if other == norm:
            return True
        other_tokens = _topic_tokens(other)
        if tokens and other_tokens:
            union = tokens | other_tokens
            if union and len(tokens & other_tokens) / len(union) >= 0.8:
                return True
    return False


def pick_topic(
    state: Dict[str, Any],
    today: date,
    *,
    requested: Optional[str] = None,
    repeat_after_days: int = 180,
    rng: Optional[random.Random] = None,
) -> str:
    if requested and requested.strip():
        return requested.strip()
    rng = rng or random.Random(today.toordinal())
    candidates = [
        topic
        for topic in TOPIC_BANK
        if not is_recent_duplicate(topic, state, today, repeat_after_days)
    ]
    if candidates:
        return rng.choice(candidates)

    # The curated bank is exhausted for this window. Reuse the least recently
    # used bank topic rather than inventing a low-quality premise.
    last_used: Dict[str, date] = {}
    for record in state.get("topics") or []:
        used = _record_date(record)
        key = _normalize_topic(str(record.get("topic") or ""))
        if used and key and (key not in last_used or used > last_used[key]):
            last_used[key] = used
    ranked = sorted(TOPIC_BANK, key=lambda item: last_used.get(_normalize_topic(item), date.min))
    return ranked[0] if ranked else rng.choice(TOPIC_BANK)


def record_topic(
    path: Path,
    state: Dict[str, Any],
    *,
    topic: str,
    slug: str,
    title: str,
    style: str,
    video: str,
    today: date,
) -> None:
    records = [
        record
        for record in state.get("topics") or []
        if not (
            str(record.get("date") or "") == today.isoformat()
            and _normalize_topic(str(record.get("topic") or "")) == _normalize_topic(topic)
        )
    ]
    records.append(
        {
            "date": today.isoformat(),
            "topic": topic,
            "slug": slug,
            "title": title,
            "style": style,
            "video": video,
        }
    )
    state["topics"] = records
    save_state(path, state)


# ----------------------------------------------------------------------- providers
def resolve_llm_mode(requested: str) -> str:
    if requested != "auto":
        return requested
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("NVIDIA_API_KEY"):
        return "nvidia"
    return "offline"


def resolve_image_provider(requested: str) -> str:
    if requested != "auto":
        return requested
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("NVIDIA_API_KEY"):
        return "nvidia"
    if os.environ.get("POLLINATIONS_API_KEY"):
        return "pollinations"
    if os.environ.get("REPLICATE_API_TOKEN") and os.environ.get("REPLICATE_VERSION"):
        return "replicate"
    return "stub"


def resolve_tts_provider(requested: str) -> str:
    if requested != "auto":
        return requested
    if os.environ.get("ELEVENLABS_API_KEY"):
        return "elevenlabs"
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        return "espeak"
    return "stub"


def build_runtime_config(
    base: Dict[str, Any],
    *,
    out_dir: Path,
    work_dir: Path,
    max_duration: Optional[float],
    image_provider: str,
    tts_provider: str,
    image_model: Optional[str],
    tts_voice: Optional[str],
    title_text: Optional[str] = None,
    llm_mode: str = "offline",
    script_model: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = copy.deepcopy(base or {})
    project = cfg.setdefault("project", {})
    project["out_dir"] = str(out_dir.resolve())
    project["work_dir"] = str(work_dir.resolve())
    if max_duration is not None:
        project["max_duration"] = float(max_duration)

    # The narration has already been written and length-checked. When an LLM is
    # available, let it split the script and write real visual prompts (one
    # call); otherwise the deterministic stub splitter is used. The stub is
    # also the fallback if the LLM call/parse fails or alters the narration.
    script = cfg.setdefault("script", {})
    script["provider"] = "stub"
    script.pop("preserve_text", None)
    if llm_mode in ("openai", "nvidia"):
        key_env, base = _script_endpoint(llm_mode)
        chosen = _script_model(script_model, llm_mode)
        script["provider"] = "openai"
        script["api_key_env"] = key_env
        script["base_url"] = base.rstrip("/")
        script["model"] = chosen
        script["fallback"] = "stub"
        script["preserve_text"] = True
        if "qwen" in chosen.lower():
            script["chat_template_kwargs"] = {"enable_thinking": False}

    images = cfg.setdefault("images", {})
    images["provider"] = image_provider
    if image_provider == "openai":
        images["model"] = image_model or os.environ.get("OPENAI_IMAGE_MODEL") or "gpt-image-1"
        images["api_key_env"] = "OPENAI_API_KEY"
        images["base_url"] = (
            os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
    elif image_provider == "nvidia":
        images["model"] = (
            image_model
            or os.environ.get("NVIDIA_IMAGE_MODEL")
            or "black-forest-labs/flux.2-klein-4b"
        )
        images["api_key_env"] = "NVIDIA_API_KEY"
        images["base_url"] = (
            os.environ.get("NVIDIA_IMAGE_BASE_URL")
            or "https://ai.api.nvidia.com/v1/genai"
        ).rstrip("/")
        fallback = (os.environ.get("NVIDIA_IMAGE_FALLBACK") or "pollinations").strip().lower()
        if fallback in ("", "none", "off", "false", "0"):
            images.pop("fallback", None)
        else:
            images["fallback"] = fallback
    elif image_provider == "pollinations":
        images["model"] = (
            image_model
            or os.environ.get("POLLINATIONS_IMAGE_MODEL")
            or "flux"
        )
        images["api_key_env"] = "POLLINATIONS_API_KEY"
        images.pop("base_url", None)
    elif image_provider == "replicate":
        images["api_key_env"] = "REPLICATE_API_TOKEN"
        images["version"] = os.environ.get("REPLICATE_VERSION", "")
        images.pop("base_url", None)

    tts = cfg.setdefault("tts", {})
    tts["provider"] = tts_provider
    if tts_provider == "elevenlabs":
        tts["api_key_env"] = "ELEVENLABS_API_KEY"
        tts["voice"] = (
            tts_voice
            or os.environ.get("ELEVENLABS_VOICE_ID")
            or "21m00Tcm4TlvDq8ikWAM"
        )
    elif tts_provider == "espeak":
        tts["voice"] = tts_voice or "en-us"

    if title_text:
        cfg.setdefault("title", {})["text"] = title_text
    return cfg


# ------------------------------------------------------------------------ pipeline
def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path.resolve())


def run_vgt(
    *,
    cfg_path: Path,
    script_path: Path,
    style: str,
    name: str,
    video_path: Path,
    log,
) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "vgt",
        "-c",
        str(cfg_path),
        "run",
        str(script_path),
        "--style",
        style,
        "--name",
        name,
        "--out",
        str(video_path),
        "--json",
        "--quiet",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        out = (proc.stdout or "").strip()
        detail = "\n".join(part for part in (err, out) if part)
        raise DailyShortError(f"vgt run failed ({proc.returncode}):\n{detail[-4000:]}")
    try:
        return json.loads(proc.stdout.strip())
    except json.JSONDecodeError as exc:
        raise DailyShortError(f"vgt returned non-JSON output: {proc.stdout[-4000:]!r}") from exc


def _write_metadata(path: Path, metadata: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _github_output(values: Dict[str, str]) -> None:
    target = os.environ.get("GITHUB_OUTPUT")
    if not target:
        return
    with open(target, "a", encoding="utf-8") as fh:
        for key, value in values.items():
            clean = str(value).replace("\r", " ").replace("\n", " ")
            fh.write(f"{key}={clean}\n")


def _step_summary(metadata: Dict[str, Any]) -> None:
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if not target:
        return
    lines = [
        "## Daily cartoon short",
        "",
        f"- **Topic:** {metadata['topic']}",
        f"- **Title:** {metadata['title']}",
        f"- **Style:** {metadata['style']}",
        f"- **Duration:** {metadata['duration']:.2f}s",
        f"- **Words:** {metadata['word_count']}",
        f"- **Video:** `{metadata['video']}`",
        f"- **Providers:** script={metadata['providers']['script']}, "
        f"images={metadata['providers']['images']}, tts={metadata['providers']['tts']}",
    ]
    with open(target, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- CLI
def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected YYYY-MM-DD, got {value!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pick a fresh topic, write a ~60s cartoon script and render it with vgt.",
    )
    parser.add_argument("--topic", help="explicit topic premise (overrides fresh selection)")
    parser.add_argument("--style", default="cartoon", help="vgt style name or YAML path")
    parser.add_argument("--date", type=_parse_date, default=None, help="run date (default: UTC today)")
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="base daily YAML config")
    parser.add_argument("--out-dir", type=Path, help="output directory (default: config out_dir)")
    parser.add_argument("--work-dir", type=Path, help="intermediate directory (default: config work_dir)")
    parser.add_argument(
        "--llm",
        choices=("auto", "openai", "nvidia", "offline"),
        default="auto",
        help="script generator; auto prefers OPENAI_API_KEY, then NVIDIA_API_KEY",
    )
    parser.add_argument(
        "--image-provider",
        choices=("auto", "openai", "nvidia", "pollinations", "replicate", "sdwebui", "stub"),
        default="auto",
    )
    parser.add_argument(
        "--tts-provider",
        choices=("auto", "elevenlabs", "espeak", "piper", "stub"),
        default="auto",
    )
    parser.add_argument("--script-model", help="chat model for the script (OpenAI or NVIDIA)")
    parser.add_argument("--image-model", help="image model (OpenAI or NVIDIA; provider default otherwise)")
    parser.add_argument("--tts-voice", help="provider-specific voice id/name")
    parser.add_argument(
        "--max-duration",
        type=float,
        help="override the final duration cap in seconds (default comes from config)",
    )
    parser.add_argument(
        "--repeat-after-days",
        type=int,
        default=180,
        help="treat topics used within this window as recent (default: 180)",
    )
    parser.add_argument("--dry-run", action="store_true", help="select topic and write script only")
    return parser


def _resolve_dir(value: Optional[Path], default: str) -> Path:
    path = value if value is not None else Path(default)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def run(args: argparse.Namespace) -> int:
    def log(message: str) -> None:
        print(f"[daily-short] {message}", file=sys.stderr, flush=True)

    today = args.date or datetime.now(timezone.utc).date()
    state_path = args.state_file if args.state_file.is_absolute() else (REPO_ROOT / args.state_file)
    config_path = args.config if args.config.is_absolute() else (REPO_ROOT / args.config)
    if not config_path.exists():
        raise DailyShortError(f"config not found: {config_path}")
    base_config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    project_cfg = base_config.get("project") or {}
    out_dir = _resolve_dir(args.out_dir, str(project_cfg.get("out_dir") or "out"))
    work_dir = _resolve_dir(args.work_dir, str(project_cfg.get("work_dir") or ".vgt"))

    state = load_state(state_path)
    requested = " ".join((args.topic or "").split()).rstrip(".") or None
    if requested and is_recent_duplicate(requested, state, today, args.repeat_after_days):
        log(f"warning: explicit topic was used recently: {requested!r}")
    topic = pick_topic(
        state,
        today,
        requested=requested,
        repeat_after_days=args.repeat_after_days,
    )
    topic = " ".join(topic.split()).rstrip(".")
    if not topic:
        raise DailyShortError("topic is empty")
    if len(topic) > 240:
        raise DailyShortError("topic must be 240 characters or fewer")
    log(f"topic: {topic}")

    llm_mode = resolve_llm_mode(args.llm)
    generated = generate_script(
        topic,
        args.style,
        llm=llm_mode,
        model=args.script_model,
        log=log,
    )
    script = generated["script"]
    count = word_count(script)
    log(f"script: {count} words ({generated['source']})")

    image_provider = resolve_image_provider(args.image_provider)
    tts_provider = resolve_tts_provider(args.tts_provider)
    log(f"providers: script={generated['source']}, images={image_provider}, tts={tts_provider}")

    name = f"{today.strftime('%Y%m%d')}-{slugify(topic, max_len=28)}"
    preview = {
        "dry_run": bool(args.dry_run),
        "date": today.isoformat(),
        "topic": topic,
        "style": args.style,
        "title": generated["title"],
        "word_count": count,
        "script": script,
        "description": generated["description"],
        "tags": generated["tags"],
        "providers": {
            "script": generated["source"],
            "images": image_provider,
            "tts": tts_provider,
        },
    }
    if args.dry_run:
        print(json.dumps(preview, indent=2, ensure_ascii=False))
        return 0

    runtime = build_runtime_config(
        base_config,
        out_dir=out_dir,
        work_dir=work_dir,
        max_duration=args.max_duration,
        image_provider=image_provider,
        tts_provider=tts_provider,
        image_model=args.image_model,
        tts_voice=args.tts_voice,
        title_text=generated["title"],
        llm_mode=llm_mode,
        script_model=args.script_model,
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = work_dir / f".daily-{name}.config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(runtime, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    script_path = work_dir / f"{name}.script.txt"
    script_path.write_text(script + "\n", encoding="utf-8")
    video_path = out_dir / f"{name}.mp4"
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"rendering {video_path}")
    result = run_vgt(
        cfg_path=cfg_path,
        script_path=script_path,
        style=args.style,
        name=name,
        video_path=video_path,
        log=log,
    )
    final_video = Path(result.get("out_path") or video_path)
    if not final_video.exists():
        raise DailyShortError(f"vgt reported success but no video exists: {final_video}")
    duration = probe_duration(str(final_video))
    if duration <= 0:
        raise DailyShortError(f"could not probe rendered duration: {final_video}")
    max_duration = args.max_duration
    if max_duration is None:
        max_duration = runtime.get("project", {}).get("max_duration")
    if max_duration and duration > float(max_duration) + 0.01:
        raise DailyShortError(
            f"rendered video is {duration:.2f}s, above max_duration={float(max_duration):g}s"
        )

    pacing = None
    project_file = work_dir / str(result.get("slug") or name) / "project.json"
    if project_file.exists():
        try:
            pacing = json.loads(project_file.read_text(encoding="utf-8")).get("meta", {}).get("pacing")
        except (OSError, json.JSONDecodeError):
            pacing = None

    metadata = dict(preview)
    metadata.update(
        {
            "dry_run": False,
            "slug": str(result.get("slug") or name),
            "title": generated["title"],
            "video": _relative(final_video),
            "video_path": str(final_video.resolve()),
            "duration": round(duration, 3),
            "pacing": pacing,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    metadata_path = out_dir / f"{metadata['slug']}.json"
    _write_metadata(metadata_path, metadata)
    latest_path = out_dir / "latest.json"
    _write_metadata(latest_path, metadata)

    record_topic(
        state_path,
        state,
        topic=topic,
        slug=metadata["slug"],
        title=metadata["title"],
        style=args.style,
        video=metadata["video"],
        today=today,
    )
    _github_output(
        {
            "video": str(final_video.resolve()),
            "metadata": str(metadata_path.resolve()),
            "latest_metadata": str(latest_path.resolve()),
            "slug": metadata["slug"],
            "title": metadata["title"],
            "duration": f"{duration:.3f}",
            "topic": topic,
        }
    )
    _step_summary(metadata)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
