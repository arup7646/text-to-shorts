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
        f"cinematic vertical shot of {core}, dramatic natural light, "
        "shallow depth of field, high detail, no text"
    )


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
        if not self.api_key:
            raise ProviderError(
                f"missing API key: set {self.cfg.get('api_key_env') or 'OPENAI_API_KEY'}"
            )
        try:
            import requests
        except ImportError as exc:  # pragma: no cover
            raise ProviderError("install the http extra: pip install 'videogpt-open[http]'") from exc

        system = self.system_prompt or (
            "You write narration for a vertical short video. Return strict JSON: "
            '{"title": str, "scenes": [{"text": str, "image_prompt": str}]}.'
        )
        user = (
            f"Split this script into exactly {scenes} scenes.\n"
            f"Keep each scene's spoken text under {max_chars} characters.\n\n"
            f"SCRIPT:\n{script}"
        )
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "temperature": float(self.cfg.get("temperature", 0.7)),
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=float(self.cfg.get("timeout", 120)),
        )
        if response.status_code >= 400:
            raise ProviderError(f"LLM HTTP {response.status_code}: {response.text[:300]}")
        payload = response.json()
        content = payload["choices"][0]["message"]["content"]
        data = _parse_json_blob(content)
        out_scenes = []
        for item in data.get("scenes") or []:
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            out_scenes.append(
                {
                    "text": text,
                    "image_prompt": str(item.get("image_prompt") or fallback_visual(text)),
                }
            )
        if not out_scenes:
            raise ProviderError("LLM returned no usable scenes")
        return {"title": str(data.get("title") or "").strip(), "scenes": out_scenes}


register("llm", "stub", StubLLM)
register("llm", "openai", OpenAILLM)
