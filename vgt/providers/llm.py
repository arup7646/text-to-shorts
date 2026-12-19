"""Script providers: turn a plain script into a title and scene list."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

from .base import ProviderError, register

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this",
    "these", "those", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "we",
    "you", "they", "he", "she", "i", "my", "our", "your", "their", "his", "her",
    "not", "no", "so", "very", "just", "can", "will", "would", "could", "should",
    "have", "has", "had", "do", "does", "did", "about", "into", "over", "under",
    "there", "here", "when", "while", "how", "why", "what", "who", "which",
    # narration filler that produces word-salad image prompts
    "first", "second", "third", "fourth", "fifth", "next", "finally",
    "immediately", "suddenly", "actually", "absolutely", "basically",
    "literally", "probably", "maybe", "really", "still", "already", "again",
    "somehow", "anyway", "everything", "everybody", "everyone", "someone",
    "somebody", "something", "nothing", "nobody", "anyone", "anything",
    "okay", "well",
}

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> List[str]:
    parts = [p.strip() for p in SENTENCE_SPLIT.split(text or "") if p and p.strip()]
    return parts


def chunk_sentences(sentences: List[str], n: int) -> List[str]:
    """Group sentences into ~n balanced chunks, never dropping text."""
    if not sentences:
        return []
    n = max(1, min(n, len(sentences)))
    total = sum(len(s) for s in sentences) or 1
    target = total / n
    groups: List[str] = []
    current: List[str] = []
    current_len = 0
    for sentence in sentences:
        current.append(sentence)
        current_len += len(sentence)
        if len(groups) < n - 1 and current_len >= target:
            groups.append(" ".join(current))
            current = []
            current_len = 0
    if current:
        groups.append(" ".join(current))
    while len(groups) > n:  # merged tail overflow
        groups[-2] = groups[-2] + " " + groups[-1]
        groups.pop()
    return groups


def keywords(text: str, limit: int = 7) -> List[str]:
    words = re.findall(r"[A-Za-z][A-Za-z'-]+", text)
    scored = []
    seen = set()
    for word in words:
        low = word.lower()
        if low in STOPWORDS or len(low) < 4 or low in seen:
            continue
        seen.add(low)
        scored.append(word)
    # longest / rarest words first, keep original order for readability
    chosen = sorted(scored, key=lambda w: -len(w))[:limit]
    order = {w: i for i, w in enumerate(scored)}
    chosen.sort(key=lambda w: order[w])
    return chosen


def fallback_visual(text: str) -> str:
    kws = keywords(text)
    core = ", ".join(kws) if kws else "an atmospheric landscape"
    return (
        f"vertical story illustration of {core}, clear focal point, "
        "expressive composition, high detail, no text"
    )


def _scene_from_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Accept our schema and the hosted app's `Parsed` shape."""
    images = item.get("imagesDescriptions") or item.get("images_descriptions") or []
    if isinstance(images, str):
        images = [images]
    text = (
        item.get("text")
        or item.get("voiceoverDescription")
        or item.get("voiceover_description")
        or ""
    ).strip()
    prompt = item.get("image_prompt") or item.get("imagePrompt") or ""
    if not prompt and images:
        prompt = str(images[0])
    scene: Dict[str, Any] = {"text": text, "image_prompt": prompt or fallback_visual(text)}
    for key in ("motion", "transition", "effect", "keyword"):
        value = item.get(key)
        if value:
            scene[key] = str(value)
    return scene


def _normalize_scenes(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = data.get("scenes")
    if not raw and data.get("parsed") is not None:
        raw = data["parsed"]
    if isinstance(raw, dict):
        raw = [raw]
    if isinstance(raw, list) and raw and isinstance(raw[0], str):
        raw = [{"voiceoverDescription": s} for s in raw]
    out: List[Dict[str, Any]] = []
    for item in raw or []:
        if isinstance(item, str):
            item = {"voiceoverDescription": item}
        if not isinstance(item, dict):
            continue
        scene = _scene_from_item(item)
        if scene["text"]:
            out.append(scene)
    if not out and data.get("answer"):
        # plain-text answer: one scene per sentence
        for sentence in split_sentences(str(data["answer"])):
            out.append({"text": sentence, "image_prompt": fallback_visual(sentence)})
    return out


class StubLLM:
    """Deterministic offline script splitter.

    Produces the same schema an LLM returns, so switching providers does not
    change downstream stages.
    """

    name = "stub"

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

    def generate(self, script: str, *, scenes: int = 4, max_chars: int = 170) -> Dict[str, Any]:
        sentences = split_sentences(script)
        if not sentences:
            raise ProviderError("script is empty")
        chunks = chunk_sentences(sentences, scenes)
        result_scenes = []
        for chunk in chunks:
            result_scenes.append(
                {"text": chunk, "image_prompt": fallback_visual(chunk)}
            )
        title = " ".join(sentences[0].split()[:9]).rstrip(".,;:")
        return {"title": title, "scenes": result_scenes}


def _parse_json_blob(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass
    raise ProviderError("LLM response was not valid JSON")


def _same_words(script: str, result: Dict[str, Any]) -> bool:
    """True when scene texts preserve the narration word-for-word."""
    wanted = re.findall(r"[a-z0-9']+", script.lower())
    got = re.findall(
        r"[a-z0-9']+",
        " ".join(str(s.get("text", "")) for s in result.get("scenes") or []).lower(),
    )
    return wanted == got


class OpenAILLM:
    """Any OpenAI-compatible chat completions endpoint."""

    name = "openai"

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.base_url = (cfg.get("base_url") or "https://api.openai.com/v1").rstrip("/")
        self.model = cfg.get("model") or "gpt-4o-mini"
        self.api_key = os.environ.get(cfg.get("api_key_env") or "OPENAI_API_KEY", "")
        self.system_prompt = cfg.get("system_prompt") or ""

    def generate(self, script: str, *, scenes: int = 4, max_chars: int = 170) -> Dict[str, Any]:
        try:
            result = self._generate_remote(script, scenes=scenes, max_chars=max_chars)
            if self.cfg.get("preserve_text") and not _same_words(script, result):
                raise ProviderError("LLM altered the narration while splitting scenes")
            return result
        except Exception:
            if self.cfg.get("fallback") in (True, "stub"):
                return StubLLM(self.cfg).generate(script, scenes=scenes, max_chars=max_chars)
            raise

    def _generate_remote(self, script: str, *, scenes: int = 4, max_chars: int = 170) -> Dict[str, Any]:
        if not self.api_key:
            raise ProviderError(
                f"missing API key: set {self.cfg.get('api_key_env') or 'OPENAI_API_KEY'}"
            )
        try:
            import requests
        except ImportError as exc:  # pragma: no cover
            raise ProviderError("install the http extra: pip install 'text-to-shorts[http]'") from exc

        system = self.system_prompt or (
            "You split finished narration into scenes for a vertical short video. "
            "Keep the spoken narration verbatim and in order: do not rewrite, add "
            "or remove words. Return strict JSON: "
            '{"title": str, "scenes": [{"text": str, "image_prompt": str, '
            '"motion": str, "transition": str, "effect": str, "keyword": str}]}. '
            "image_prompt describes one concrete visual moment for an image model "
            "(subject, action, setting, mood, art direction) and must never ask "
            "for on-screen text, words, letters or captions. "
            "motion is one of zoom_in, zoom_out, pan_left, pan_right, pan_up, "
            "pan_down, none. transition is an ffmpeg xfade name such as fade, "
            "dissolve, wipeleft, zoomin. effect is one of warm, cool, mono, "
            "vignette, grain, contrast or empty. keyword is a short stock-footage "
            "search phrase. The last four fields are optional."
        )
        user = (
            f"Split this script into exactly {scenes} scenes.\n"
            f"Keep each scene's spoken text under {max_chars} characters.\n"
            "Preserve the narration text verbatim and in order.\n\n"
            f"SCRIPT:\n{script}"
        )
        payload = {
            "model": self.model,
            "temperature": float(self.cfg.get("temperature", 0.7)),
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        extra_body = self.cfg.get("extra_body")
        if isinstance(extra_body, dict):
            payload.update(extra_body)
        template_kwargs = self.cfg.get("chat_template_kwargs")
        if isinstance(template_kwargs, dict):
            payload["chat_template_kwargs"] = template_kwargs
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=float(self.cfg.get("timeout", 120)),
        )
        if response.status_code >= 400:
            raise ProviderError(f"LLM HTTP {response.status_code}: {response.text[:300]}")
        payload = response.json()
        content = payload["choices"][0]["message"]["content"]
        data = _parse_json_blob(content)
        out_scenes = _normalize_scenes(data)
        if not out_scenes:
            raise ProviderError("LLM returned no usable scenes")
        return {"title": str(data.get("title") or "").strip(), "scenes": out_scenes}


register("llm", "stub", StubLLM)
register("llm", "openai", OpenAILLM)
